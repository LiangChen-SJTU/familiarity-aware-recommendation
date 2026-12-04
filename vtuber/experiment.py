from pathlib import Path
import argparse,json,random,signal,time,hashlib
import numpy as np
import torch
from core import dump,torch_save,npz_save,rng_state,rng_restore
from datasets import Dataset
from networks import Network,conditional
from inputs import sha
from verify_data import verify_arrays

KS=(1,5,10,20,40)
def metrics(rank,repeat):
 out={}
 for name,keep in [('overall',np.ones(len(rank),bool)),('return',repeat),('explore',~repeat)]:
  r=rank[keep];m={'events':int(len(r))}
  for k in KS:
   m['HR@'+str(k)]=float(np.mean(r<=k)) if len(r) else None
   m['NDCG@'+str(k)]=float(np.mean((r<=k)/np.log2(r+1))) if len(r) else None
  out[name]=m
 return out

def tops(x):
 k=min(41,x.shape[1]);v=x.topk(k,dim=1).values
 if k<41:v=torch.nn.functional.pad(v,(0,41-k),value=-torch.inf)
 return v

@torch.no_grad()
def evaluate(model,data,split,mode,batch_size=64,check=lambda:None):
 model.eval();parts={k:[] for k in ['rank','r_top','e_top','r_target','e_target','count','repeat','official_repeat','event']}
 for lo in range(0,len(data.indices[split]),batch_size):
  check();ix=np.arange(lo,min(lo+batch_size,len(data.indices[split])));b=data.batch(split,ix)
  score=model.scores(b);assert bool(torch.isfinite(score[b['active']]).all())
  r=b['active']&b['seen'];e=b['active']&~b['seen'];lr=conditional(score,r);le=conditional(score,e)
  sup=b['active'] if mode in ('unified','native-bce') else (r if mode=='return' else e)
  lp=conditional(score,sup);target=lp.gather(1,b['target_index'][:,None]);rank=((lp>=target)&sup).sum(1).clamp_min(1)
  values=dict(rank=rank,r_top=tops(lr),e_top=tops(le),r_target=lr.gather(1,b['target_index'][:,None]).squeeze(1),e_target=le.gather(1,b['target_index'][:,None]).squeeze(1),count=torch.stack([e.sum(1),r.sum(1)],1),repeat=b['repeat'],official_repeat=b['official_repeat'],event=b['event'])
  for k,v in values.items():parts[k].append(v.cpu().numpy())
 return {k:np.concatenate(v) for k,v in parts.items()}

def merged(r,e,alpha):
 for k in ['repeat','event','count']:assert np.array_equal(r[k],e[k]),k
 count=r['count'];lr=np.where(count[:,0]>0,np.log(alpha),0);le=np.where(count[:,1]>0,np.log1p(-alpha),0)
 target=np.where(r['repeat'],r['r_target']+lr,e['e_target']+le);assert np.isfinite(target).all()
 rank=(r['r_top']+lr[:,None]>=target[:,None]).sum(1)+(e['e_top']+le[:,None]>=target[:,None]).sum(1)
 return metrics(np.minimum(rank,41),r['repeat'])

def calibrate(rv,ev,rt,et):
 trials=[dict(alpha=float(a),valid=merged(rv,ev,float(a))) for a in np.arange(1,50)/50]
 best=max(trials,key=lambda x:(x['valid']['overall']['NDCG@20'],-abs(x['alpha']-.5),-x['alpha']))
 return dict(**best,test=merged(rt,et,best['alpha']),selection='49 alpha choices on VALID overall NDCG20',trials=trials)

def read_cache(p):
 with np.load(p,allow_pickle=False) as x:return {k:np.array(x[k]) for k in x.files}

def compare(out,modes):
 out=Path(out);report={'time':time.time(),'systems':{}}
 if 'unified' in modes and (out/'unified/complete.json').exists():
  v=read_cache(out/'unified/valid.npz');t=read_cache(out/'unified/test.npz')
  report['systems']['U']=dict(valid=metrics(v['rank'],v['repeat']),test=metrics(t['rank'],t['repeat']))
  report['systems']['C']=calibrate(v,v,t,t)
 if 'native-bce' in modes and (out/'native-bce/complete.json').exists():
  v=read_cache(out/'native-bce/valid.npz');t=read_cache(out/'native-bce/test.npz');report['systems']['native-BCE']=dict(valid=metrics(v['rank'],v['repeat']),test=metrics(t['rank'],t['repeat']))
 if all((out/m/'complete.json').exists() for m in ['return','explore']):
  report['systems']['D']=calibrate(*[read_cache(out/m/(s+'.npz')) for s in ['valid','test'] for m in ['return','explore']])
 report['complete']=all((out/m/'complete.json').exists() for m in modes)
 dump(out/'comparison.json',report);return report

def train(args):
 root=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 frozen=json.loads((root/'freeze.json').read_text())
 for n,d in frozen.items():assert sha(root/n)==d,n
 protocol=json.loads((root/'protocol.json').read_text());cfg=protocol['training']
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed+100003*args.replica)
 if args.device.startswith('cuda'):torch.cuda.manual_seed_all(args.seed+100003*args.replica)
 data=Dataset(args.dataset,args.assets,args.cache,args.device)
 expected=protocol['assets'][args.dataset];verify_arrays(Path(args.assets), 'assets')
 if args.dataset=='vtuber':verify_arrays(Path(args.cache), 'cache')
 identity=dict(freeze=sha(root/'freeze.json'),data=data.identity,dataset=args.dataset,family=args.family,mode=args.mode,seed=args.seed,replica=args.replica,member_seed=args.seed+100003*args.replica)
 if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
 else:
  assert not (out/'last.pt').exists() and not (out/'complete.json').exists()
  dump(out/'identity.json',identity)
 if (out/'complete.json').exists():
  old=json.loads((out/'complete.json').read_text());assert old['identity']==identity
  for name,key in [('best.pt','selected_checkpoint_sha256'),('valid.npz','valid_sha256'),('test.npz','test_sha256')]:assert sha(out/name)==old[key],name
  return 0
 model=Network(args.family,data).to(data.device)
 opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
 state=dict(epoch=0,offset=0,steps=0,best=-1.,bad=0,selected_epoch=None,spent=0.)
 cp=out/'last.pt'
 if cp.exists():
  x=torch.load(cp,map_location='cpu',weights_only=False);assert x['identity']==identity
  model.load_state_dict(x['model']);opt.load_state_dict(x['optimizer']);state.update(x['state']);rng_restore(x['rng'])
 selected=np.arange(len(data.indices['train']))
 if args.mode in ('return','explore'):selected=selected[data.repeat['train']==(args.mode=='return')]
 assert len(selected)>0
 start=time.monotonic();prior=state['spent'];stopped=[False];deadline=start+args.window_seconds;last_save=start
 signal.signal(signal.SIGTERM,lambda *_:stopped.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stopped.__setitem__(0,True))
 def save():
  nonlocal last_save
  state['spent']=prior+time.monotonic()-start
  torch_save(cp,dict(identity=identity,state=state.copy(),model=model.state_dict(),optimizer=opt.state_dict(),rng=rng_state()));last_save=time.monotonic()
 def check():
  if stopped[0] or time.monotonic()>deadline-30:
   save();dump(out/'yield.json',dict(identity=identity,checkpoint_sha256=sha(cp),state=state,reason='signal' if stopped[0] else 'maintenance'));raise InterruptedError
 def progress(phase,**kw):dump(out/'progress.json',dict(time=time.time(),identity=identity,phase=phase,epoch=state['epoch']+1,steps=state['steps'],offset=state['offset'],spent=prior+time.monotonic()-start,**kw))
 try:
  while state['epoch']<cfg['max_epochs'] and state['bad']<cfg['patience']:
   order=np.random.default_rng(args.seed+state['epoch']).permutation(selected);model.train()
   for lo in range(state['offset'],len(order),cfg['batch']):
    check();ids=order[lo:lo+cfg['batch']];opt.zero_grad(set_to_none=True);total=0.
    for z in range(0,len(ids),cfg['micro']):
     b=data.batch('train',ids[z:z+cfg['micro']]);loss=model.loss(b,args.mode);assert bool(torch.isfinite(loss))
     (loss*(len(b['sequence'])/len(ids))).backward();total+=float(loss.detach())*len(b['sequence'])/len(ids)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert bool(torch.isfinite(norm));opt.step();state['steps']+=1;state['offset']=lo+len(ids)
    if state['steps']<=3 or state['steps']%20==0:progress('training',loss=total,train_rows=len(selected))
    if state['steps']==20 or time.monotonic()-last_save>120:save()
   save();progress('validation');v=evaluate(model,data,'valid',args.mode,cfg['eval_batch'],check)
   own=np.ones(len(v['rank']),bool) if args.mode in ('unified','native-bce') else v['repeat']==(args.mode=='return')
   quality=metrics(v['rank'][own],v['repeat'][own])['overall']['NDCG@20'];state['epoch']+=1;state['offset']=0
   if quality>state['best']:
    state.update(best=quality,bad=0,selected_epoch=state['epoch']);torch_save(out/'best.pt',dict(identity=identity,model=model.state_dict(),epoch=state['epoch'],quality=quality));npz_save(out/'valid.npz',**v)
   else:state['bad']+=1
   dump(out/f'valid-{state["epoch"]:03d}.json',dict(epoch=state['epoch'],quality=quality,best=state['best'],bad=state['bad']));save()
  # Keep last.pt as the matched training model/Adam/RNG state during TEST.
  best=torch.load(out/'best.pt',map_location='cpu',weights_only=False);assert best['identity']==identity;model.load_state_dict(best['model'])
  def test_check():
   if stopped[0] or time.monotonic()>deadline-30:
    dump(out/'yield.json',dict(identity=identity,checkpoint_sha256=sha(cp),state=state,reason='test_interrupted'));raise InterruptedError
  progress('test');t=evaluate(model,data,'test',args.mode,cfg['eval_batch'],test_check);npz_save(out/'test.npz',**t)
  dump(out/'complete.json',dict(complete=True,identity=identity,state=state,selected_checkpoint_sha256=sha(out/'best.pt'),valid_sha256=sha(out/'valid.npz'),test_sha256=sha(out/'test.npz'),stop_reason='patience' if state['bad']>=cfg['patience'] else 'epochs'))
  progress('complete');return 0
 except InterruptedError:return 75

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['dataset','assets','cache','family','mode','output']:p.add_argument('--'+k,required=True)
 p.add_argument('--seed',type=int,required=True);p.add_argument('--replica',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--window-seconds',type=float,default=3600)
 raise SystemExit(train(p.parse_args()))
