"""One finite trajectory: full TRAIN permutations, common VALID, exact full-state continuation."""
import argparse,copy,signal,time
from pathlib import Path
import numpy as np
import torch
from io_utils import *
from data import Inputs
from models import Model
from evaluation import evaluate
def record(*args, **kwargs): pass

def resolve_config(protocol,spec,work):
    if 'config' in spec:return copy.deepcopy(spec['config'])
    seal=read(Path(work)/(spec['group']+'-selection.json'));assert seal and seal['freeze']==sha(HERE/'freeze.json') and seal['protocol']==sha(HERE/'protocol.json') and seal['TEST_used'] is False
    winner=seal['winner'];assert winner in protocol['groups'][spec['group']]['hpo'] and seal['config']==protocol['cases'][winner]['config']
    assert seal['config_sha256']==digest(seal['config'])
    return dict(seal['config'],**spec['overrides'])
def identity(case,spec,cfg,data):return dict(case=case,seed=spec['seed'],family=spec['family'],domain='author',freeze=sha(HERE/'freeze.json'),protocol=sha(HERE/'protocol.json'),data=sha(data.root/'tensor-manifest.json'),config_sha256=digest(cfg))
def optimizer(m,cfg):
    stage=cfg[m.stage] if m.stage in ['pretrain','finetune'] else cfg
    return torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=stage['lr'],weight_decay=stage['wd'],eps=1e-8)
def order(data,seed_value,epoch):return np.random.RandomState(seed_value+104729*epoch).permutation(data.ids['train'])

def verify_history_state(state):
    history=state['history'];assert isinstance(history,list) and len(history)==state['epoch']
    assert all(isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) for x in history)
    previous=history[-1] if history else None;declines=0
    for left,right in zip(history,history[1:]):declines=declines+1 if right<left else 0
    assert state['previous']==previous and type(state['declines']) is int and state['declines']==declines,'VALID early-stop history mismatch'

def update(m,opt,data,ids,step,micro,capture=False):
    m.train();m.step=step;opt.zero_grad(set_to_none=True);total=0.;inputs=[]
    for offset in range(0,len(ids),micro):
        b=data.batch(ids[offset:offset+micro])
        if capture:inputs.append(digest({k:sha_tensor(v) for k,v in b.items()}))
        loss=m.loss(b,data)*len(b['target'])/len(ids)
        assert loss.ndim==0 and bool(torch.isfinite(loss));loss.backward();total+=float(loss.detach())
    finite=[torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None]
    assert finite and bool(torch.stack(finite).all())
    grads={n:p.grad.detach().clone() for n,p in m.named_parameters() if p.grad is not None} if capture else {}
    opt.step()
    return total,grads,inputs
def sha_tensor(v):return __import__('hashlib').sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

class Train:
    def __init__(self,a):
        self.a=a;self.p=read(HERE/'protocol.json');self.spec=self.p['cases'][a.case];self.cfg=resolve_config(self.p,self.spec,a.work)
        self.out=Path(a.work)/a.case;self.out.mkdir(parents=True,exist_ok=True);self.data=Inputs(a.data,a.device,self.cfg['history_length']);self.ident=identity(a.case,self.spec,self.cfg,self.data)
        assert self.ident['data']==self.p['data_manifest_sha256']['author'];seed(self.spec['seed'])
        ta=self.cfg['predictor']=='ta';stage='pretrain' if ta else 'single'
        self.state=dict(stage=stage,epoch=0,total_epochs=0,offset=0,steps=0,stage_steps=0,phase='train',history=[],best=-1.,best_raw=-1.,declines=0,previous=None,gates=0,
          samples=0,seconds=0.,train_seconds={},valid_seconds={},peak_reserved_bytes=0,stage_peak_reserved_bytes={},pretrain_seal=None,selection=None,raw_selection=None,gate_evidence=[])
        self.valid=None;self.model=Model(self.data.meta,self.cfg,a.device,stage,self.spec['seed']);self.opt=optimizer(self.model,self.cfg)
        if (self.out/'last.pt').exists():
            v=torch.load(self.out/'last.pt',map_location='cpu',weights_only=False);assert v['identity']==self.ident
            self.state=v['state'];verify_history_state(self.state);self.model=Model(self.data.meta,self.cfg,a.device,self.state['stage'],self.spec['seed']);self.model.load_state_dict(v['model']);self.opt=optimizer(self.model,self.cfg);self.opt.load_state_dict(v['optimizer']);self.valid=v['valid'];restore(v['rng'])
            if self.state['stage']=='finetune':assert self.state['pretrain_seal']==sha(self.out/'pretrain-complete.json') and read(self.out/'pretrain-complete.json')['checkpoint_sha256']==sha(self.out/'pretrain-best.pt')
        self.start=time.monotonic();self.prior=self.state['seconds'];self.saved=self.start;self.halt=False
        for s in [signal.SIGTERM,signal.SIGINT]:signal.signal(s,lambda *_:setattr(self,'halt',True))
    def stop(self):return self.halt or time.monotonic()-self.start>self.a.seconds-120
    def record_peak(self):
        current=torch.cuda.max_memory_reserved() if str(self.a.device).startswith('cuda') else 0
        self.state['peak_reserved_bytes']=max(self.state.get('peak_reserved_bytes',0),current)
        peaks=self.state.setdefault('stage_peak_reserved_bytes',{});stage=self.state['stage']
        peaks[stage]=max(peaks.get(stage,0),current)
    def pack(self):
        self.record_peak()
        self.state['seconds']=self.prior+time.monotonic()-self.start
        return dict(identity=self.ident,config=self.cfg,state=copy.deepcopy(self.state),model=self.model.state_dict(),optimizer=self.opt.state_dict(),rng=rng(),valid=self.valid)
    def checkpoint(self):
        save(self.out/'last.pt',self.pack());self.saved=time.monotonic();dump(self.out/'progress.json',dict(time=time.time(),**self.state,microbatch=self.micro(),effective_batch=256))
    def valid_save(self,s):self.valid=s;self.checkpoint()
    def micro(self):return 256 if self.cfg['predictor']=='ta' else 128
    def train_batch(self,ids):
        tick=time.monotonic();value=self.retained(ids)
        return value,time.monotonic()-tick
    def retained(self,ids):
        if self.state['gates']<2:
            ref=copy.deepcopy(self.model);refopt=optimizer(ref,self.cfg);refopt.load_state_dict(copy.deepcopy(self.opt.state_dict()));before=rng()
            actual,grad,inputs=update(self.model,self.opt,self.data,ids,self.state['steps'],self.micro(),True);after=rng();restore(before)
            expected,gref,iref=update(ref,refopt,self.data,ids,self.state['steps'],self.micro(),True);afterref=rng()
            assert inputs==iref and actual==expected and same(grad,gref) and same(self.model.state_dict(),ref.state_dict()) and same(self.opt.state_dict(),refopt.state_dict()) and same(after,afterref),'retained actual/reference mismatch'
            self.state['gate_evidence'].append(dict(stage=self.state['stage'],update=self.state['steps']+1,input_hashes=inputs,loss=actual,gradient_tensors=len(grad),model_Adam_RNG_exact=True));restore(after);self.state['gates']+=1
        else:actual,_,_=update(self.model,self.opt,self.data,ids,self.state['steps'],self.micro())
        return actual
    def transition(self):
        assert self.state['stage']=='pretrain'
        self.record_peak()
        # Crash-safe immutable transition: an uncommitted last.pt may replay this exact transition.
        (self.out/'pretrain-best.pt').write_bytes((self.out/'best.pt').read_bytes())
        seal=dict(identity=self.ident,checkpoint_sha256=sha(self.out/'pretrain-best.pt'),selection=self.state['selection'],epochs=self.state['epoch'],TEST_used=False)
        dump(self.out/'pretrain-complete.json',seal);v=torch.load(self.out/'pretrain-best.pt',map_location='cpu',weights_only=False)
        if str(self.a.device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        before=rng();m=Model(self.data.meta,self.cfg,self.a.device,'pretrain',self.spec['seed']);m.load_state_dict(v['model']);m.transition();self.model=m;self.opt=optimizer(m,self.cfg);restore(before)
        self.state.update(stage='finetune',epoch=0,offset=0,phase='train',stage_steps=0,gates=0,history=[],best=-1.,best_raw=-1.,declines=0,previous=None,selection=None,raw_selection=None,pretrain_seal=sha(self.out/'pretrain-complete.json'));self.valid=None;self.checkpoint()
    def run(self):
        while True:
            stage=self.state['stage'];limit=100 if stage=='single' else 50
            while self.state['epoch']<limit and self.state['declines']<4:
                if self.state['phase']=='train':
                    perm=order(self.data,self.spec['seed'],self.state['total_epochs'])
                    while self.state['offset']<len(perm):
                        if self.stop():self.checkpoint();return 75
                        chosen=perm[self.state['offset']:self.state['offset']+256];loss,elapsed=self.train_batch(chosen)
                        self.state['train_seconds'][stage]=self.state['train_seconds'].get(stage,0.)+elapsed
                        self.state['offset']+=len(chosen);self.state['steps']+=1;self.state['stage_steps']+=1;self.state['samples']+=len(chosen)
                        if self.state['steps']%20==0:record('train',len(chosen),elapsed,self.micro())
                        if self.state['stage_steps']==80 or time.monotonic()-self.saved>60:self.checkpoint()
                        gatepath=self.out/(stage+'-GPU-acceptance.json')
                        if self.state['stage_steps']>=80 and not gatepath.exists():
                            assert self.state['gates']==2;save(self.out/(stage+'-gate.pt'),self.pack())
                            gate=dict(identity=self.ident,passed=True,stage=stage,steps=self.state['steps'],stage_steps=self.state['stage_steps'],gates=2,actual_updates_retained=True,microbatch=self.micro(),effective_batch=256,device=self.a.device,
                              checkpoint_path=stage+'-gate.pt',checkpoint_sha256=sha(self.out/(stage+'-gate.pt')),updates=self.state['gate_evidence'])
                            dump(gatepath,gate)
                            if not (self.out/'GPU-acceptance.json').exists():
                                (self.out/'gate.pt').write_bytes((self.out/(stage+'-gate.pt')).read_bytes());dump(self.out/'GPU-acceptance.json',dict(gate,checkpoint_path='gate.pt'))
                    self.state['phase']='valid';self.valid=None;self.checkpoint()
                grid=self.p['selection']['grid'];result,self.valid=evaluate(self.model,self.data,'valid',grid,self.valid,self.valid_save,self.stop)
                if result is None:self.checkpoint();return 75
                self.state['valid_seconds'][stage]=self.state['valid_seconds'].get(stage,0.)+result['seconds'];score=result['ndcg20'];raw=result['grid_metrics'][grid.index(0.)]
                prior=self.state['previous'];self.state['declines']=self.state['declines']+1 if prior is not None and score<prior else 0;self.state['previous']=score;self.state['history'].append(score)
                for label,metric,filename,bias in [('selection',score,'best.pt',result['b']),('raw_selection',raw,'best-native.pt',0.)]:
                    key='best' if label=='selection' else 'best_raw'
                    if metric>self.state[key]:
                        self.state[key]=metric;self.state[label]=dict(ndcg20=metric,b=bias,epoch=self.state['epoch']+1,total_epoch=self.state['total_epochs']+1,stage=stage,TEST_used=False)
                        value=self.pack();value['selection']=self.state[label];save(self.out/filename,value)
                        dump(self.out/('selection.json' if label=='selection' else 'raw-selection.json'),dict(identity=self.ident,**self.state[label],checkpoint_sha256=sha(self.out/filename)))
                dump(self.out/(stage+f"-epoch-{self.state['epoch']+1:03d}.json"),dict(identity=self.ident,VALID=result,declines=self.state['declines'],loss=locals().get('loss')))
                self.state.update(epoch=self.state['epoch']+1,total_epochs=self.state['total_epochs']+1,offset=0,phase='train');self.valid=None;self.checkpoint()
            if stage=='pretrain':self.transition();continue
            self.state['phase']='complete';self.checkpoint()
            dump(self.out/'complete.json',dict(complete=True,identity=self.ident,state=self.state,selection=read(self.out/'selection.json'),raw_selection=read(self.out/'raw-selection.json'),best_sha256=sha(self.out/'best.pt'),raw_sha256=sha(self.out/'best-native.pt'),last_sha256=sha(self.out/'last.pt'),
              stop_reason='four_strict_VALID_declines' if self.state['declines']>=4 else 'epoch_cap',parameters=self.model.cost(),peak_reserved_bytes=self.state['peak_reserved_bytes'],stage_peak_reserved_bytes=self.state['stage_peak_reserved_bytes']));return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--data',required=True);p.add_argument('--work',required=True);p.add_argument('--seconds',type=float,default=13500);p.add_argument('--device',default='cuda');a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if read(HERE/'protocol.json')['cases'][a.case]['kind']=='eval':
        from final_eval import run
        return run(a)
    return Train(a).run()
if __name__=='__main__':raise SystemExit(main())
