from pathlib import Path
import json,hashlib
import numpy as np
import torch
from inputs import sha

class Dataset:
 def __init__(self,kind,assets,cache,device):
  self.kind=kind;self.path=Path(assets);self.device=torch.device(device)
  self.manifest=json.loads((self.path/'manifest.json').read_text());self.identity=sha(self.path/'manifest.json')
  if kind=='twitch':
   for name,value in self.manifest['files'].items():assert sha(self.path/name)==value['sha256'],name
   self.n_items=self.manifest['items'];self.n_users=self.manifest['users'];self.window=16
   self.available=torch.tensor(np.load(self.path/'available.npy'),device=device,dtype=torch.long)
   self.rows={s:{k:torch.as_tensor(np.load(self.path/f'{s}-{k}.npy'),device=device,dtype=torch.bool if k in ('repeat','official_repeat') else torch.long) for k in ['sequence','target','time','user','repeat','official_repeat','history_time']} for s in ['train','valid','test']}
   self.indices={s:np.arange(len(r['target'])) for s,r in self.rows.items()}
   self.repeat={s:r['repeat'].cpu().numpy() for s,r in self.rows.items()}
   self.official={s:r['official_repeat'].cpu().numpy() for s,r in self.rows.items()}
   self.popularity=np.bincount(self.rows['train']['target'].cpu().numpy(),minlength=self.n_items+1)
  else:
   if kind.startswith('yambda'):
    from music_inputs import Inputs,BatchBuilder
   else:
    from inputs import Inputs
    from core import BatchBuilder
   self.d=Inputs(assets,cache);self.builder=BatchBuilder(self.d);self.n_items=self.d.n_items;self.n_users=self.d.n_users;self.window=50
   self.indices={s:np.asarray(a) for s,a in self.d.indices.items()}
   self.repeat={s:np.asarray(self.d.strict_repeat[a]) for s,a in self.indices.items()}
   self.official=self.repeat;self.popularity=np.asarray(self.d.popularity)
  assert all(len(x)>0 for x in self.indices.values())

 def batch(self,split,indices):
  ix=np.asarray(indices,dtype=np.int64)
  if self.kind=='twitch':
   t=torch.as_tensor(ix,device=self.device);row={k:v[t] for k,v in self.rows[split].items()}
   row['items']=self.available[row['time']];row['active']=row['items']>0
   row['seen']=((row['items'][:,:,None]==row['sequence'][:,None,:])&(row['sequence'][:,None,:]>0)).any(-1)&row['active']
   match=(row['items']==row['target'][:,None])&row['active'];assert bool((match.sum(1)==1).all());row['target_index']=match.long().argmax(1)
   row['event']=t;return row
  events=self.indices[split][ix];d=self.d
  if self.kind.startswith('yambda'):
   sequence,ts,_=d.history(events);items=np.asarray(d.catalog);active=np.ones((len(ix),len(items)),bool);seen=np.zeros_like(active)
   for j,e in enumerate(events):seen[j,np.searchsorted(items,self.builder.seen(e))]=True
  else:
   raw=self.builder.numpy(events);sequence=raw['sequence'];items=raw['items'];active=raw['active'];seen=raw['seen'];_,ts,_=d.history(events)
  values=dict(sequence=sequence,history_time=ts,items=items,active=active,seen=seen,target=np.asarray(d.i[events]),target_index=np.searchsorted(items,d.i[events]),user=np.asarray(d.u[events]),time=np.asarray(d.time[events]),repeat=np.asarray(d.strict_repeat[events]),official_repeat=np.asarray(d.strict_repeat[events]),event=events)
  result={k:torch.as_tensor(np.array(v),device=self.device,dtype=torch.bool if k in ('active','seen','repeat','official_repeat') else torch.long) for k,v in values.items()}
  assert bool(result['active'].gather(1,result['target_index'][:,None]).all())
  return result

 def train_events(self):
  assert self.kind.startswith('yambda')
  e=self.indices['train'];return np.asarray(self.d.u[e]),np.asarray(self.d.i[e]),np.asarray(self.d.time[e]),np.asarray(self.d.strict_repeat[e])

 def prefix(self,split,indices):
  result=[]
  for e in self.indices[split][indices]:
   lo=int(self.d.offsets[self.d.u[e]]);hi=int(self.d.ends[e]);items=np.asarray(self.d.i[lo:hi]);times=np.asarray(self.d.time[lo:hi]);keep=(items>0)&(items<=self.n_items)
   result.append((items[keep],times[keep],np.asarray(self.d.strict_repeat[lo:hi])[keep]))
  return result
