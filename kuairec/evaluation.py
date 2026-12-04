"""Complete legal-catalog ranking, deterministic calibration, resumable user statistics."""
import time
import numpy as np
import torch
from upstream.matrix_models import conditional
from io_utils import rng,restore

def grid_ranks(scores,b,data,grid,mode='native'):
    c,r=b['candidates'],b['repeat']
    if mode=='normalized':scores=torch.where(r,conditional(scores,r),conditional(scores,c&~r))
    ranks=[]
    for i in range(0,len(grid),8):
        v=torch.tensor(grid[i:i+8],device=scores.device,dtype=scores.dtype)
        z=(scores[:,None,:]+r[:,None,:]*v[None,:,None]).masked_fill(~c[:,None,:],-torch.inf)
        target=z.gather(2,b['target'][:,None,None].expand(-1,len(v),1))
        lower=data.raw_video[None,None,:]<data.raw_video[b['target']][:,None,None]
        ranks.append(1+(((z>target)|((z==target)&lower))&c[:,None,:]).sum(2))
    return torch.cat(ranks,1)

@torch.inference_mode()
def evaluate(model,data,split,grid,state=None,checkpoint=lambda _:None,stop=lambda:False,micro=128,mode='native',zero_noise=False,detail=False):
    before=rng();model.eval();ids=data.ids[split];nu=data.meta['users'];started=time.monotonic();saved=started
    if state is None:
        state=dict(offset=0,sums=np.zeros((nu,len(grid)),np.float64),counts=np.zeros(nu,np.int64),seconds=0.,latencies=[],records=[],grid=grid,split=split,mode=mode,zero_noise=zero_noise)
    assert state['grid']==grid and state['split']==split and state['mode']==mode and state['zero_noise']==zero_noise
    prior=state['seconds']
    try:
        while state['offset']<len(ids):
            if stop():state['seconds']=prior+time.monotonic()-started;checkpoint(state);return None,state
            offset=state['offset'];chosen=ids[offset:offset+micro]
            if data.device.type=='cuda':torch.cuda.synchronize()
            tick=time.monotonic();b=data.batch(chosen);s=model.scores(b,data,sampling_seed=91000019+(1 if split=='valid' else 2),zero_noise=zero_noise)
            assert bool(torch.isfinite(s[b['candidates']]).all())
            ranks=grid_ranks(s,b,data,grid,mode).cpu().numpy();u=b['user'].cpu().numpy();g=(ranks<=20)/np.log2(ranks+1)
            np.add.at(state['sums'],u,g);np.add.at(state['counts'],u,1)
            if detail:
                assert len(grid)==1
                z=s
                if mode=='normalized':z=torch.where(b['repeat'],conditional(z,b['repeat']),conditional(z,b['candidates']&~b['repeat']))
                z=z+b['repeat']*grid[0];order=torch.argsort(z,descending=True,stable=True)[:,:20]
                state['records'].append(dict(query=np.asarray(chosen),user=u,rank=ranks[:,0],repeat=b['repeat'].gather(1,b['target'][:,None]).squeeze(1).cpu().numpy(),
                  top_video=data.raw_video[order].cpu().numpy(),top_author=data.cata_raw[order].cpu().numpy(),top_valid=b['candidates'].gather(1,order).cpu().numpy()))
            if data.device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.monotonic()-tick;state['latencies'].append(elapsed*1000);state['offset']+=len(chosen);state['seconds']=prior+time.monotonic()-started
            def record(*args, **kwargs): pass
            record(split,len(chosen),elapsed,micro)
            if time.monotonic()-saved>60:checkpoint(state);saved=time.monotonic()
        present=state['counts']>0;metrics=(state['sums'][present]/state['counts'][present,None]).mean(0)
        best=min(range(len(grid)),key=lambda j:(-metrics[j],abs(grid[j]),grid[j]))
        result=dict(ndcg20=float(metrics[best]),b=grid[best],grid_metrics=metrics.tolist(),grid=grid,requests=len(ids),users=int(present.sum()),seconds=state['seconds'],
          latency_ms_p50_p95=np.quantile(state['latencies'],[.5,.95]).tolist(),mode=mode,zero_noise=zero_noise)
        return result,state
    finally:restore(before)

def report(state,nu):
    records={k:np.concatenate([r[k] for r in state['records']]) for k in state['records'][0]};rank=records['rank'];users=records['user'];rep=records['repeat'];result={};per=dict(user=np.arange(nu))
    for name,mask in [('overall',np.ones(len(rank),bool)),('familiar_author',rep),('new_author',~rep)]:
        n=np.bincount(users[mask],minlength=nu);used=n>0;per[name+'_counts']=n
        result[name]=dict(requests=int(mask.sum()),users=int(used.sum()),metrics={})
        for k in [5,10,20]:
            r=rank[mask];gain=(r<=k)/np.log2(r+1);s=np.bincount(users[mask],weights=gain,minlength=nu);score=s/n.clip(1)
            result[name]['metrics'][str(k)]=dict(ndcg_macro=float(score[used].mean()) if used.any() else None,ndcg_micro=float(gain.mean()) if len(r) else None,hr_micro=float((r<=k).mean()) if len(r) else None)
            per[name+'_ndcg'+str(k)]=score
    legal=records['top_valid'];result['coverage']=dict(videos=int(len(np.unique(records['top_video'][legal]))),authors=int(len(np.unique(records['top_author'][legal]))),short_of20=int((legal.sum(1)<20).sum()),requests=len(rank))
    return result,per,records
