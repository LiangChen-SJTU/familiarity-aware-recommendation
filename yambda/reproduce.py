"""Official SASRec-128 with separate validation / full fits and a familiarity offset."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
UP=HERE/'official'/'benchmarks'
def imports():
    metric=UP/'yambda/evaluation/metrics.py'
    if not metric.is_file() or hashlib.sha256(metric.read_bytes()).hexdigest()!='4744dc464e58be1e0b5677b96145894cf20268dbaa4122a864db1c007dbc6f9f':
        raise RuntimeError('Run python setup_sources.py yambda to install the paper-era aggregate NDCG evaluator.')
    sys.path[:0]=[str(UP/'models'/'sasrec'),str(UP)]
    import data,science
    from model import SASRecEncoder
    return data,science,SASRecEncoder
def train(a):
    data,science,_=imports()
    cache=science.make_cache(a.assets/'sequential/50m/listens.parquet',a.stage,data)
    spec=importlib.util.spec_from_file_location('official_train',UP/'models/sasrec/train.py')
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    native.preprocess=lambda *args,**kwargs:data.Data(cache['train'].lazy(),None,None,cache['mapping'])
    native.main.main(args=['--exp_name',a.stage,'--data_dir',str(a.assets),'--checkpoint_dir',str(a.output),'--size','50m','--interaction','listens','--seed',str(a.seed),'--embedding_dim','128'],standalone_mode=False)
def measure(a,cfg,state,stage):
    data,science,Encoder=imports()
    if torch.device(a.device).type=='cuda':torch.set_float32_matmul_precision('high')
    from resident import Evaluation
    from yambda.evaluation.ranking import Ranked,Targets
    from yambda.evaluation.metrics import calc_metrics
    cache=science.make_cache(a.assets/'sequential/50m/listens.parquet',stage,data)
    ev=Evaluation(cache,a.device)
    model=Encoder(cache['num_items'],200,128,2,2,dropout=0).to(a.device).eval()
    model.load_state_dict(state)
    size=len(ev.users) if not a.limit else min(a.limit,len(ev.users))
    biases=cfg['grid'] if stage=='valid' else [cfg['familiar_offset']]
    rankings={b:[] for b in biases}
    with torch.inference_mode():
        for lo in range(0,size,a.batch):
            batch,mask=ev.batch(lo,min(a.batch,size-lo))
            score=model(batch)@model.item_embeddings.weight.T
            c=science.conditional_top(score,mask)
            for bias in biases:
                ids,_=science.merge(c['r_ids'],c['r_logp'],c['e_ids'],c['e_logp'],c['gate_logodds'],bias)
                rankings[bias].append(ids.cpu())
    users=torch.tensor(ev.users[:size])
    targets=Targets(users,[torch.tensor(v) for v in ev.targets[:size]])
    def ndcg(b,k):return float(calc_metrics(Ranked(users,torch.cat(rankings[b]),num_item_ids=ev.catalog),targets,[f'ndcg@{k}'])['ndcg'][k])
    if stage=='valid':
        scores={b:ndcg(b,100) for b in biases};b=max(scores,key=lambda v:(scores[v],-abs(v),-v))
        return {'familiar_offset':b,'validation_ndcg100':scores[b]}
    return {'users':size,'NDCG@10':ndcg(biases[0],10)}
def evaluate_release(args,config,state):
    return measure(args,config,state,'full')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['train','select','test'])
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--stage',choices=['valid','full'],default='valid')
    p.add_argument('--batch',type=int,default=128);p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);imports()
    if a.action=='train':train(a)
    else:
        stage='valid' if a.action=='select' else 'full';seal=a.output/'selection.json'
        cfg=json.loads((HERE/'grid.json').read_text()) if stage=='valid' else json.loads(seal.read_text())
        model=torch.load(a.output/(stage+'_best_state.pth'),map_location='cpu',weights_only=False)
        result=measure(a,cfg,model.state_dict(),stage)
        (seal if stage=='valid' else a.output/'test.json').write_text(json.dumps(result,indent=2))
        print(result)

