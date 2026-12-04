"""Score a published recipe on prepared public inputs; use --limit for a smoke run."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
def load_component(config,role,folder):
    meta=config['components'][role]
    from hashlib import file_digest
    path=folder/meta['file']
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=meta['sha256']:raise ValueError('Weight digest mismatch: '+role)
    return load_file(path)
def conditional(logits,support):
    safe=support.clone()
    safe[~safe.any(1),0]=True
    return logits.masked_fill(~safe,-torch.inf).log_softmax(1).masked_fill(~support,-torch.inf)
def mix(r,e,seen,active,q):
    a=seen&active;b=(~seen)&active
    lr=conditional(r,a).double()+b.any(1)[:,None].double()*math.log(q)
    le=conditional(e,b).double()+a.any(1)[:,None].double()*math.log1p(-q)
    return torch.where(seen,lr,le)
@torch.inference_mode()
def run(a):
    ds=a.dataset;cfg=json.loads((ROOT/'models.json').read_text())[ds][str(a.seed)]
    sys.path.insert(0,str(ROOT/ds))
    if ds=='kuairec':
        from models import Model
        from data import Inputs
        from evaluation import evaluate
        d=Inputs(a.assets,a.device,splits=(a.split,))
        if a.limit:d.ids[a.split]=d.ids[a.split][:a.limit]
        recipe=json.loads((ROOT/ds/'protocol.json').read_text())['cases'][f'seed-{a.seed}']['config']
        model=Model(d.meta,recipe,a.device,'finetune',a.seed)
        model.load_state_dict(load_component(cfg,'ta-rec',a.weights),strict=True)
        model.eval()
        score,_=evaluate(model,d,a.split,[cfg['familiar_offset']],micro=a.batch)
        return {'requests':score['requests'],'users':score['users'],'NDCG@20':score['ndcg20']}
    if ds=='yambda':
        from reproduce import evaluate_release
        return evaluate_release(a,cfg,load_component(cfg,'sasrec',a.weights))
    if ds=='twitch':
        from engine import Data,Expert
        d=Data(a.assets,a.device);models=[]
        for role in ['narm-return','hgn-explore']:
            m=Expert(*role.split('-'),d.manifest).to(a.device)
            m.load_state_dict(load_component(cfg,role,a.weights));models.append(m.eval())
        size=len(d.splits[a.split]['target'])
        def batch(ix):
            b=d.batch(a.split,ix)
            return *[m.log_prob(b)[0] for m in models],b['seen'],b['active'],b['target_index']
    elif ds=='vtuber':
        from networks import Network,conditional as group
        from datasets import Dataset
        d=Dataset(ds,a.assets,a.cache,a.device);models=[]
        for role in ['unified','auxiliary']:
            m=Network('sasrec',d).to(a.device)
            m.load_state_dict(load_component(cfg,role,a.weights));models.append(m.eval())
        size=len(d.indices[a.split])
        def batch(ix):
            b=d.batch(a.split,ix)
            one,two=[group(m.scores(b),b['active']) for m in models]
            score=torch.logaddexp(one,two)-math.log(2.)
            return score,score,b['seen'],b['active'],b['target_index']
    else:
        from inputs import Inputs
        from core import BatchBuilder
        from models import IndependentExpert
        d=Inputs(a.assets,a.cache);builder=BatchBuilder(d);models=[]
        for role in ['return','explore']:
            m=IndependentExpert('sasrec',d.n_items,dict(hidden=64,window=50,layers=1,heads=4,dropout=0.),role).to(a.device)
            if a.fits:
                checkpoint=torch.load(a.fits/role/'checkpoints'/'best.pt',map_location='cpu',weights_only=False)
                ident=checkpoint['identity']
                assert ident['arm']==role and ident['seed']==a.seed and ident['backbone']=='sasrec'
                m.load_state_dict(checkpoint['model'])
            else:
                m.load_state_dict(load_component(cfg,role,a.weights))
            models.append(m.eval())
        size=len(d.indices[a.split])
        def batch(ix):
            events=d.indices[a.split][ix];b=builder.numpy(events)
            seq,ids,seen,active=[torch.as_tensor(b[k],device=a.device) for k in ('sequence','items','seen','active')]
            good=(seq>0).any(1)
            scores=[torch.zeros((len(ix),len(ids)),device=a.device) for _ in models]
            for m,score in zip(models,scores):
                if good.any():score[good]=m.head(m.encoder(seq[good]),ids)
            if (~good).any():
                pop=torch.as_tensor(np.asarray(d.popularity)[b['items']],device=a.device,dtype=torch.float32)
                scores[1][~good]=torch.log1p(pop)
            target=torch.as_tensor(np.searchsorted(b['items'],d.i[events]),device=a.device)
            return *scores,seen,active,target
    if a.limit:size=min(size,a.limit)
    if a.fits and a.split=='test':
        selected=json.loads((a.fits/'mixture.json').read_text())
        assert selected['seed']==a.seed
        cfg['familiar_probability']=selected['familiar_probability']
    choices=[j/50 for j in range(1,50)] if a.fits and a.split=='valid' else [cfg['familiar_probability']]
    totals=np.zeros(len(choices))
    for lo in range(0,size,a.batch):
        ix=np.arange(lo,min(lo+a.batch,size))
        r,e,seen,active,target=batch(ix)
        for j,q in enumerate(choices):
            scores=mix(r,e,seen,active,q)
            actual=scores.gather(1,target[:,None]);assert torch.isfinite(actual).all()
            ranks=((scores>=actual)&active).sum(1).cpu().numpy()
            totals[j]+=float(np.sum((ranks<=20)/np.log2(1+ranks)))
    j=int(totals.argmax())
    result={'requests':size,'NDCG@20':totals[j]/size}
    if a.fits and a.split=='valid':
        result.update(familiar_probability=choices[j],seed=a.seed)
        (a.fits/'mixture.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['vtuber','twitch','kuailive','kuairec','yambda'])
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights',type=Path);source.add_argument('--fits',type=Path,help='Local KuaiLive training output root')
    p.add_argument('--assets',required=True,type=Path)
    p.add_argument('--cache',type=Path);p.add_argument('--seed',type=int,choices=[42,43,44])
    p.add_argument('--split',choices=['valid','test'],default='test');p.add_argument('--limit',type=int)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--device',default='cpu')
    args=p.parse_args()
    if args.seed is None:args.seed=43 if args.dataset=='kuailive' else 42
    if args.fits and (args.dataset!='kuailive' or args.limit):p.error('--fits requires a complete KuaiLive split')
    if args.dataset in ('vtuber','kuailive') and args.cache is None:p.error('Supply --cache for the live interval task')
    if args.dataset=='yambda' and args.split=='valid':p.error('Released Yambda weights use the full pre-TEST training period. Use the validation-stage fit to evaluate VALID.')
    torch.set_num_threads(4)
    print(json.dumps(run(args),indent=2))

