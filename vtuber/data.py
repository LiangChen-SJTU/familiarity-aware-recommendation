from pathlib import Path
import json,hashlib
import numpy as np

class Corpus:
 def __init__(self,path):
  self.path=Path(path);self.manifest=json.loads((self.path/'manifest.json').read_text())
  assert self.manifest['complete'] and self.manifest['qualified'], 'Data audit qualification required'
  assert self.manifest.get('files'),'Frozen asset hashes required'
  required={n+'.npy' for n in ['u','i','time','position','offsets','split','is_return','eval_row','eval_candidates']}
  assert required<=set(self.manifest['files']),'Manifest must cover every required asset'
  for name,expected in self.manifest['files'].items():
   h=hashlib.sha256()
   with (self.path/name).open('rb') as stream:
    for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
   assert h.hexdigest()==expected,('Asset digest mismatch',name)
  for n in ['u','i','time','position','offsets','split','is_return','eval_row','eval_candidates']:
   setattr(self,n,np.load(self.path/(n+'.npy'),mmap_mode='r'))
  self.n_items=self.manifest['authors'];self.n_users=self.manifest['users']
  self.indices={s:np.flatnonzero((self.split==v)&(self.position>0)) for s,v in [('train',0),('valid',1),('test',2)]}
  self.train_seen=[]
  for u in range(self.n_users):
   a,b=self.offsets[u:u+2];self.train_seen.append(np.unique(self.i[a:b][self.split[a:b]==0]))
 def history(self,events,window):
  seq=np.zeros((len(events),window),dtype=np.int64);ts=np.zeros_like(seq);length=np.empty(len(events),dtype=np.int64)
  for r,e in enumerate(events):
   start=max(int(self.offsets[self.u[e]]),int(e)-window);n=int(e)-start;assert n>0
   seq[r,:n]=self.i[start:e];ts[r,:n]=self.time[start:e];length[r]=n
  return seq,ts,length
 def negatives(self,events,count,rng):
  values=rng.integers(1,self.n_items+1,size=(len(events),count))
  for row,e in enumerate(events):
   excluded=self.train_seen[self.u[e]];assert len(excluded)<self.n_items
   bad=np.isin(values[row],excluded)
   while bad.any():
    values[row,bad]=rng.integers(1,self.n_items+1,size=int(bad.sum()));bad=np.isin(values[row],excluded)
  return np.column_stack([self.i[events],values])
 def candidates(self,events):return np.asarray(self.eval_candidates[self.eval_row[events]],dtype=np.int64)
 def seen(self,event):return np.unique(self.i[self.offsets[self.u[event]]:event])

class Active:
 def __init__(self,corpus):
  self.corpus=corpus;self.a={n:np.load(corpus.path/(n+'.npy'),mmap_mode='r') for n in ['active_checkpoints','active_origin','active_extra_i','active_extra_count','active_extra_offsets','room_start_t','room_start_i','room_end_t','room_end_i']}
  assert {n+'.npy' for n in self.a}<=set(corpus.manifest['files']),'Active assets require frozen hashes'
 def at(self,t):
  a=self.a;origin,step=a['active_origin'];j=int((t-origin)//step);checkpoint=origin+j*step
  counts=np.unpackbits(a['active_checkpoints'][j],bitorder='little',count=self.corpus.n_items+1).astype('int32')
  lo,hi=a['active_extra_offsets'][j:j+2];counts[a['active_extra_i'][lo:hi]]=a['active_extra_count'][lo:hi]
  for kind,delta in [('start',1),('end',-1)]:
   stamps=a['room_'+kind+'_t'];ids=a['room_'+kind+'_i'];lo=np.searchsorted(stamps,checkpoint,side='right');hi=np.searchsorted(stamps,t,side='right');np.add.at(counts,ids[lo:hi],delta)
  assert counts.min()>=0
  return counts[1:]>0

def ndcg(scores,candidates):
 scores=np.asarray(scores);assert np.isfinite(scores[:,0]).all()
 assert not np.isnan(scores).any() and not np.isposinf(scores).any(),'Invalid candidate score'
 ranks=((scores>=scores[:,0,None])&(candidates>0)).sum(1)
 return (ranks<=20)/np.log2(ranks+1)
