"""Common strict-time, repeat-preserving inputs; immutable original split/candidates."""
from pathlib import Path
import hashlib,json
import numpy as np
from data import Corpus
from sparse_active import Active

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def context(times):
    # KuaiLive milliseconds since Unix epoch, local time Asia/Shanghai.
    secs=np.asarray(times,dtype=np.int64)//1000+8*3600
    return np.stack(((secs//3600)%24,24+(secs//86400+3)%7),axis=-1)

def strict_index(c):
    ends=np.empty(len(c.i),np.int64);rep=np.zeros(len(c.i),bool)
    for u in range(c.n_users):
        a,z=map(int,c.offsets[u:u+2]);ts=np.asarray(c.time[a:z]);assert np.all(ts[1:]>=ts[:-1])
        ends[a:z]=a+np.searchsorted(ts,ts,side='left')
        seen=set();j=a
        while j<z:
            k=j+1
            while k<z and c.time[k]==c.time[j]:k+=1
            rep[j:k]=[int(x) in seen for x in c.i[j:k]]
            seen.update(map(int,c.i[j:k]));j=k
    return ends,rep

class Inputs(Corpus):
    def __init__(self,path,cache):
        super().__init__(path);cache=Path(cache)
        meta=json.loads((cache/'ready.json').read_text())
        assert meta['manifest_sha256']==sha(self.path/'manifest.json')
        for n,h in meta['files'].items():assert sha(cache/n)==h,n
        self.ends=np.load(cache/'ends.npy',mmap_mode='r')
        self.strict_repeat=np.load(cache/'strict_repeat.npy',mmap_mode='r')
        self.window_repeat=np.load(cache/'window_repeat.npy',mmap_mode='r')
        self.neighbors=np.load(cache/'neighbors.npy',mmap_mode='r')
        self.neighbor_sim=np.load(cache/'neighbor_sim.npy',mmap_mode='r')
        self.popularity=np.load(cache/'popularity.npy',mmap_mode='r')
        # Evaluation targets stay exactly those used in the frozen RepeatNet run.
        self.indices['train']=self.indices['train'][self.ends[self.indices['train']]>self.offsets[self.u[self.indices['train']]]]
        self.active=Active(self);self.cache_identity=sha(cache/'ready.json')

    def history(self,events,window=50):
        seq=np.zeros((len(events),window),np.int64);ts=np.zeros_like(seq);length=np.empty(len(events),np.int64)
        for r,e in enumerate(events):
            end=int(self.ends[e]);start=max(int(self.offsets[self.u[e]]),end-window);n=end-start
            seq[r,:n]=self.i[start:end];ts[r,:n]=self.time[start:end];length[r]=n
        assert np.all((seq==0)|(ts<self.time[events,None]))
        return seq,ts,length

    def feed(self,events,candidates,device):
        import torch
        seq,ts,length=self.history(events);his_rep=np.zeros_like(seq)
        for r,e in enumerate(events):
            end=int(self.ends[e]);n=int(length[r]);his_rep[r,:n]=self.window_repeat[end-n:end]
        values=dict(user_id=np.asarray(self.u[events]),item_id=candidates,history_items=seq,
            item_mh_features=candidates[:,:,None],history_item_mh_features=seq[:,:,None],
            context_pre_mh_features=context(self.time[events])[:,None,:],history_context_pre_mh_features=context(ts),
            lengths=length,candidates=(candidates>0).sum(1),his_repeat=his_rep,
            repeat_time=self.window_repeat[events].astype(np.int64),
            neighbor_users=self.neighbors[self.u[events]],neighbor_sim=self.neighbor_sim[self.u[events]])
        return {k:torch.as_tensor(np.array(v),device=device) for k,v in values.items()}

    def train_candidates(self,events,rng,stage,count=4):
        seq,_,_=self.history(events);out=np.zeros((len(events),51 if stage=='rep' else count+1),np.int64)
        out[:,0]=self.i[events]
        for j,e in enumerate(events):
            active=self.active.at(self.time[e]);target=int(self.i[e]);seen=np.unique(seq[j][seq[j]>0])
            if stage=='rep':
                pool=seen[(seen!=target)&active[seen-1]]
                out[j,1:1+len(pool)]=pool
            else:
                pool=np.flatnonzero(active)+1;pool=pool[pool!=target]
                assert len(pool)>0
                out[j,1:]=rng.choice(pool,count,replace=len(pool)<count)
        return out

def prepare(assets,output):
    from scipy.sparse import csr_matrix
    c=Corpus(assets);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    ends,rep=strict_index(c);train=np.flatnonzero(c.split==0)
    # Static collaborative parameters derive only from TRAIN, like model weights.
    x=csr_matrix((np.ones(len(train),np.float32),(c.u[train],c.i[train])),shape=(c.n_users,c.n_items+1))
    norm=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    x=x.multiply(1/np.maximum(norm,1e-12)[:,None]).tocsr()
    neighbors=np.empty((c.n_users,5),np.int64);sim=np.empty((c.n_users,5),np.float32)
    for lo in range(0,c.n_users,128):
        scores=(x[lo:lo+128]@x.T).toarray();scores[np.arange(len(scores)),np.arange(lo,lo+len(scores))]=-np.inf
        for j,row in enumerate(scores):
            ids=np.lexsort((np.arange(c.n_users),-row))[:5];neighbors[lo+j]=ids;sim[lo+j]=row[ids]
    pop=np.bincount(c.i[train],minlength=c.n_items+1)
    window_repeat=np.zeros(len(c.i),bool)
    for e in np.flatnonzero(rep):
        end=int(ends[e]);start=max(int(c.offsets[c.u[e]]),end-50)
        window_repeat[e]=np.any(c.i[start:end]==c.i[e])
    arrays=dict(ends=ends,strict_repeat=rep,window_repeat=window_repeat,neighbors=neighbors,neighbor_sim=sim,popularity=pop)
    for n,x in arrays.items():np.save(output/(n+'.npy'),x)
    meta=dict(complete=True,manifest_sha256=sha(Path(assets)/'manifest.json'),
        files={n+'.npy':sha(output/(n+'.npy')) for n in arrays},
        neighbor_rule='top5 cosine TRAIN user-streamer frequency, self excluded, deterministic ID ties',
        history_rule='latest50 clicks strictly earlier than query timestamp, duplicates retained',
        group_rule='target exists in complete strictly-earlier user prefix',
        groups={s:dict(events=len(ix),return_events=int(rep[ix].sum()),empty_history=int((ends[ix]==c.offsets[c.u[ix]]).sum())) for s,ix in c.indices.items()})
    (output/'ready.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--assets',required=True);p.add_argument('--output',required=True);a=p.parse_args();prepare(a.assets,a.output)
