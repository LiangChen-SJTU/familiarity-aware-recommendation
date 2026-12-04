from pathlib import Path
import hashlib,json,math,random,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from native_adapter import Expert as NativeExpert
from sas_models import IndependentExpert

KS=(1,5,10,20,40)
class Handoff(Exception):
    def __init__(self,receipt):self.receipt=receipt
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(p)
def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.pt.tmp');torch.save(value,temp);temp.replace(p)
def seed(value=42):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)
def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(value):
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch'])
    if value['cuda']:torch.cuda.set_rng_state_all(value['cuda'])

class Data:
    def __init__(self,path,device):
        self.path=Path(path);self.identity=sha(self.path/'manifest.json');self.manifest=json.loads((self.path/'manifest.json').read_text())
        for name,entry in self.manifest['files'].items():assert sha(self.path/name)==entry['sha256'],name
        self.available=torch.as_tensor(np.load(self.path/'available.npy').astype(np.int64),device=device)
        self.splits={}
        for split in ('train','valid','test'):
            self.splits[split]={}
            for field in ('sequence','target','time','user','repeat','official_repeat'):
                a=np.load(self.path/f'{split}-{field}.npy')
                self.splits[split][field]=torch.as_tensor(a,device=device,dtype=torch.bool if a.dtype==bool else torch.long)

    def batch(self,split,indices):
        row={k:v[indices] for k,v in self.splits[split].items()}
        row['candidates']=self.available[row['time']]
        row['active']=row['candidates']>0
        row['seen']=((row['candidates'][:,:,None]==row['sequence'][:,None,:]) & (row['sequence'][:,None,:]>0)).any(-1)&row['active']
        matches=(row['candidates']==row['target'][:,None])&row['active']
        assert bool((matches.sum(1)==1).all())
        row['target_index']=matches.long().argmax(1)
        return row

class Expert(nn.Module):
    def __init__(self,family,arm,manifest):
        super().__init__();self.family=family;self.arm=arm
        if family=='sasrec':
            self.core=IndependentExpert('sasrec',manifest['items'],dict(hidden=64,window=16,layers=1,heads=4,dropout=0.),arm)
        else:self.core=NativeExpert(family,manifest['users'],manifest['items'],arm,{})
    def representations(self,batch):
        sequence=batch['sequence'];lengths=(sequence>0).sum(1)
        if self.family=='sasrec':return self.core.encoder(sequence),self.core.head.weight
        native=self.core.native;native.device=sequence.device
        h=native(sequence,batch['user']) if self.family=='hgn' else native(sequence,lengths)
        table=native.item_embedding_for_prediction if self.family=='hgn' else native.item_embedding
        return h,table.weight
    def log_prob(self,batch):
        h,weight=self.representations(batch)
        scores=torch.bmm(weight[batch['candidates']],h.unsqueeze(2)).squeeze(2)
        support=batch['active']&(batch['seen'] if self.arm=='return' else ~batch['seen'])
        safe=support.clone();safe[~support.any(1),0]=True
        return F.log_softmax(scores.masked_fill(~safe,-torch.inf),1).masked_fill(~support,-torch.inf),support

def metrics(ranks,repeat,official=None):
    groups={'overall':np.ones(len(ranks),bool),'return':repeat,'explore':~repeat}
    if official is not None:groups.update(official_repeat=official,official_explore=~official)
    result={}
    for name,keep in groups.items():
        r=ranks[keep];row={'events':int(len(r))}
        for k in KS:
            row[f'HR@{k}']=float(np.mean(r<=k)) if len(r) else None
            row[f'NDCG@{k}']=float(np.mean((r<=k)/np.log2(r+1))) if len(r) else None
        result[name]=row
    return result

@torch.no_grad()
def evaluate(model,data,split,export=False,checkpoint_path=None,identity=None):
    model.eval();rows=data.splits[split];n=len(rows['target']);keep=rows['repeat'] if model.arm=='return' else ~rows['repeat']
    indices=torch.arange(n,device=rows['target'].device) if export else torch.where(keep)[0]
    caches={key:[] for key in ['target_logp','top','count','rank']};offset=0
    if checkpoint_path and Path(checkpoint_path).exists():
        saved=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        assert saved['identity']==identity and saved['split']==split and saved['export']==export
        offset=saved['offset'];caches=saved['caches']
        assert 0<=offset<=len(indices) and all(sum(len(x) for x in v)==offset for v in caches.values())
        restore_rng(saved['rng'])
    def persist():
        if checkpoint_path:
            save(checkpoint_path,dict(identity=identity,split=split,export=export,offset=offset,caches=caches,rng=rng()))
    for begin in range(offset,len(indices),128):
        if begin%1024==0 or hasattr(data,'should_yield') and data.should_yield():persist()
        if hasattr(data,'check_handoff'):data.check_handoff()
        batch=data.batch(split,indices[begin:begin+128]);logp,support=model.log_prob(batch)
        target=logp.gather(1,batch['target_index'][:,None]).squeeze(1)
        rank=((logp>=target[:,None])&support).sum(1).clamp_min(1)
        for key,value in [('target_logp',target),('top',logp.topk(min(41,logp.shape[1]),dim=1).values),('count',support.sum(1)),('rank',rank)]:
            caches[key].append(value.cpu().numpy())
        offset=begin+len(batch['target'])
    persist()
    result={key:np.concatenate(value) for key,value in caches.items()}
    chosen=keep.cpu().numpy() if export else np.ones(len(indices),bool)
    result['conditional']={f'NDCG@{k}':float(np.mean((result['rank'][chosen]<=k)/np.log2(result['rank'][chosen]+1))) for k in KS}
    result['conditional'].update({f'HR@{k}':float(np.mean(result['rank'][chosen]<=k)) for k in KS})
    result['conditional']['events']=int(chosen.sum())
    return result

def train_expert(family,arm,data,out,progress,code_identity,config,run_seed=42,export_test=True):
    name=f'{family}-{arm}';folder=out/'experts'/name;folder.mkdir(parents=True,exist_ok=True)
    identity={'data':data.identity,'code':code_identity,'family':family,'arm':arm,'config':config,'seed':run_seed}
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text());assert done['identity']==identity
        assert done['checkpoint_sha256']==sha(folder/'best.pt')
        return folder
    seed(run_seed);model=Expert(family,arm,data.manifest).to(data.available.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rows=data.splits['train'];selected=rows['repeat'] if arm=='return' else ~rows['repeat']
    training_indices=torch.where(selected)[0];assert len(training_indices)>0
    state=dict(epoch=0,offset=0,steps=0,best=-1.,bad=0,selected_epoch=None,phase='train',history=[])
    if (folder/'latest.pt').exists():
        cp=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False);assert cp['identity']==identity
        model.load_state_dict(cp['model']);optimizer.load_state_dict(cp['optimizer']);state.update(cp['state']);restore_rng(cp['rng'])
    gate=data.acceptance_factory(folder,identity) if hasattr(data,'acceptance_factory') else None
    last_save=time.time()
    def checkpoint():
        nonlocal last_save
        save(folder/'latest.pt',dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),state=state.copy(),rng=rng()))
        last_save=time.time()
    def check_handoff():
        reason=data.should_yield() if hasattr(data,'should_yield') else None
        if reason:
            if state['phase']!='export':checkpoint()
            raise Handoff(dict(expert=name,reason=reason,state=state.copy(),checkpoint=str(folder/'latest.pt'),
                checkpoint_sha256=sha(folder/'latest.pt'),identity=identity,retryable=reason in ('parent_finished','physical_segment','signal')))
    data.check_handoff=check_handoff
    check_handoff()
    while state['epoch']<config['max_epochs'] and state['bad']<config['patience']:
        order=np.random.default_rng(run_seed+state['epoch']).permutation(len(training_indices))
        if state['offset'] and 'order_sha256' in state:assert state['order_sha256']==hashlib.sha256(order.tobytes()).hexdigest()
        state['order_sha256']=hashlib.sha256(order.tobytes()).hexdigest();state['phase']='train'
        model.train()
        for start in range(state['offset'],len(order),config['effective_batch']):
            logical=training_indices[torch.as_tensor(order[start:start+config['effective_batch']],device=data.available.device)]
            if gate:gate.before_step(model,optimizer,logical,state)
            optimizer.zero_grad(set_to_none=True);loss_sum=0.
            for micro in logical.split(config['micro_batch']):
                batch=data.batch('train',micro);logp,_=model.log_prob(batch)
                loss=-logp.gather(1,batch['target_index'][:,None]).sum()/len(logical)
                assert bool(torch.isfinite(loss));loss.backward();loss_sum+=float(loss.detach())
                if gate:gate.input_and_loss(batch,loss)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['clip_norm']);assert bool(torch.isfinite(norm))
            optimizer.step();state['steps']+=1;state['offset']=start+len(logical)
            if gate:gate.after_step(model,optimizer,state)
            if state['steps']==1 or state['steps']%10==0:
                progress('training',expert=name,epoch=state['epoch']+1,steps=state['steps'],offset=state['offset'],events=len(order),loss=loss_sum,
                         max_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if data.available.is_cuda else 0,max_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if data.available.is_cuda else 0)
            if state['steps']==20 or time.time()-last_save>=120:checkpoint()
            if state['steps']%10==0:check_handoff()
        progress('validation',expert=name,epoch=state['epoch']+1,steps=state['steps'])
        state['phase']='valid'
        checkpoint()
        valid_path=folder/f'valid-epoch{state["epoch"]+1:03d}.pt'
        validation=evaluate(model,data,'valid',checkpoint_path=valid_path,
                            identity=dict(expert=identity,epoch=state['epoch'],steps=state['steps']))['conditional'];score=validation['NDCG@20']
        state['epoch']+=1;state['offset']=0
        if score>state['best']:
            state.update(best=score,bad=0,selected_epoch=state['epoch'])
            save(folder/'best.pt',dict(identity=identity,model=model.state_dict(),epoch=state['epoch'],score=score))
        else:state['bad']+=1
        state['history'].append(dict(epoch=state['epoch'],score=score,metrics=validation))
        write(folder/f'valid-epoch{state["epoch"]:03d}.json',validation);checkpoint()
    best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);assert best['identity']==identity
    state['phase']='export';checkpoint()
    model.load_state_dict(best['model']);progress('export',expert=name,steps=state['steps'],selected_epoch=best['epoch'])
    summaries={}
    for split in (('valid','test') if export_test else ('valid',)):
        cache=evaluate(model,data,split,export=True,checkpoint_path=folder/f'{split}-export.pt',
                       identity=dict(expert=identity,best=sha(folder/'best.pt'))) ;summaries[split]=cache.pop('conditional')
        np.savez(folder/f'{split}.npz',**cache)
    write(folder/'complete.json',dict(identity=identity,steps=state['steps'],epochs=state['epoch'],selected_epoch=best['epoch'],
        stop_reason='patience' if state['bad']>=config['patience'] else 'epoch_limit',checkpoint_sha256=sha(folder/'best.pt'),conditional=summaries))
    del model,optimizer;torch.cuda.empty_cache()
    return folder

def mix(return_dir,explore_dir,data,out,name,seal_only=False):
    rdone=json.loads((return_dir/'complete.json').read_text());edone=json.loads((explore_dir/'complete.json').read_text())
    assert rdone['identity']['data']==edone['identity']['data']==data.identity
    assert rdone['identity']['arm']=='return' and edone['identity']['arm']=='explore'
    def ranks(split,alpha):
        r=np.load(return_dir/f'{split}.npz');e=np.load(explore_dir/f'{split}.npz')
        repeat=data.splits[split]['repeat'].cpu().numpy()
        assert np.all((r['count']+e['count'])>0)
        lr=np.where(e['count']>0,math.log(alpha),0);le=np.where(r['count']>0,math.log1p(-alpha),0)
        target=np.where(repeat,r['target_logp']+lr,e['target_logp']+le);assert np.isfinite(target).all()
        rank=(r['top']+lr[:,None]>=target[:,None]).sum(1)+(e['top']+le[:,None]>=target[:,None]).sum(1)
        rank=np.maximum(rank,1)
        return metrics(rank,repeat,data.splits[split]['official_repeat'].cpu().numpy())
    trials=[dict(alpha=float(a),valid=ranks('valid',float(a))) for a in np.arange(1,50)/50]
    selected=max(trials,key=lambda r:r['valid']['overall']['NDCG@20'])
    seal=dict(system=name,selected_alpha=selected['alpha'],valid=selected['valid'],TEST_used=False,
              data_identity=data.identity,return_best_sha256=rdone['checkpoint_sha256'],explore_best_sha256=edone['checkpoint_sha256'],
              return_valid_sha256=sha(return_dir/'valid.npz'),explore_valid_sha256=sha(explore_dir/'valid.npz'))
    seal_path=out/f'{name}-VALID-sealed.json'
    if seal_path.exists():assert json.loads(seal_path.read_text())==seal
    else:write(seal_path,seal)
    if seal_only:return seal
    result=dict(system=name,selected_alpha=selected['alpha'],valid=selected['valid'],test=ranks('test',selected['alpha']),
        return_expert=rdone,explore_expert=edone,selection='VALID only;49 predefined alpha values',data_identity=data.identity)
    write(out/f'{name}.json',result)
    return result
