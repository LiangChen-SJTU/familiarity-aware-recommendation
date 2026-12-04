"""One immutable trajectory followed by fixed, resumable TEST diagnostics."""
import argparse,copy,os,signal,time
from pathlib import Path
import numpy as np
import torch
from io_utils import *
from runner import Train,identity
from data import Inputs
from models import Model
from evaluation import evaluate,report

def source(a,spec):
    if 'reuse' not in spec:return Path(a.work)/a.case
    return Path(a.reuse)/spec['reuse']

def train_evidence(a,spec,protocol):
    root=source(a,spec);completion=read(root/'complete.json')
    assert completion and completion['complete']
    if 'reuse' in spec:
        reuse=read(HERE/'reuse-manifest.json')[a.case]
        assert completion==reuse['complete'] and reuse['config']==spec['config']
        assert completion['identity']['freeze']==reuse['source_freeze'] and completion['identity']['protocol']==reuse['source_protocol']
        assert completion['identity']['seed']==spec['seed'] and completion['identity']['case']==spec['reuse']
    else:
        expected=dict(case=a.case,seed=spec['seed'],family=spec['family'],domain='author',freeze=sha(HERE/'freeze.json'),
                      protocol=sha(HERE/'protocol.json'),data=protocol['data_manifest_sha256']['author'],config_sha256=digest(spec['config']))
        assert completion['identity']==expected
    assert completion['identity']['data']==protocol['data_manifest_sha256']['author']
    assert completion['identity']['config_sha256']==digest(spec['config'])
    for name,key in [('best.pt','best_sha256'),('best-native.pt','raw_sha256')]:assert sha(root/name)==completion[key]
    for name,key,weight in [('selection.json','selection','best.pt'),('raw-selection.json','raw_selection','best-native.pt')]:
        assert read(root/name)==completion[key] and completion[key]['TEST_used'] is False
        chosen=completion[key];v=torch.load(root/weight,map_location='cpu',weights_only=False)
        assert chosen['identity']==v['identity']==completion['identity'] and v['config']==spec['config']
        assert chosen['checkpoint_sha256']==sha(root/weight)
        assert {k:x for k,x in chosen.items() if k not in ('identity','checkpoint_sha256')}==v['selection']
        assert v['state']['stage']==chosen['stage']
    return completion

def plans(a,spec,completion):
    rows=[dict(name='raw',checkpoint='best-native.pt',b=0.,noise='full',steps=2),
          dict(name='calibrated',checkpoint='best.pt',b=completion['selection']['b'],noise='full',steps=2)]
    if a.case.startswith('g1-') and '-h0-' in a.case:
        for noise,steps in [('none',2),('initial',2),('reverse',2),('none',1),('none',4)]:
            rows.append(dict(name=f'fixed_b_{noise}_{steps}',checkpoint='best.pt',b=completion['selection']['b'],noise=noise,steps=steps))
    for r in rows:r['checkpoint_sha256']=completion['best_sha256' if r['checkpoint']=='best.pt' else 'raw_sha256']
    return rows

def expected_artifacts(plan,index):
    return {row['name']+suffix for row in plan[:index] for suffix in ('-test.json','-per-user.npz','-per-request.npz')}

def verify_eval(path,ident,seal,expected_ids=None):
    folder=Path(path).parent;document=read(folder/'VALID-sealed.json');plan=document['plans']
    assert sha(folder/'VALID-sealed.json')==seal and document['identity']==ident
    v=torch.load(path,map_location='cpu',weights_only=False)
    assert v['identity']==ident and v['seal_sha256']==seal and type(v['index']) is int and 0<=v['index']<=len(plan)
    assert {'py','np','torch','cuda'}<=v['rng'].keys()
    assert set(v['artifacts'])==expected_artifacts(plan,v['index'])
    for name,pin in v['artifacts'].items():assert Path(name).name==name and sha(folder/name)==pin
    for row in plan[:v['index']]:
        result=read(folder/(row['name']+'-test.json'))
        assert result['identity']==ident and result['plan']==row and result['selection_seal_sha256']==seal
    s=v['evaluation']
    if s is not None:
        assert v['index']<len(plan) and s['split']=='test' and s['grid']==[plan[v['index']]['b']] and s['mode']=='native'
        assert s['offset']==int(s['counts'].sum()) and np.isfinite(s['sums']).all() and (s['counts']>=0).all()
        assert len(s['records']) and sum(len(r['query']) for r in s['records'])==s['offset'] if s['offset'] else not s['records']
        sums=np.zeros_like(s['sums']);counts=np.zeros_like(s['counts']);queries=[]
        assert sums.shape==(len(counts),1) and np.issubdtype(counts.dtype,np.integer)
        for record in s['records']:
            assert set(record)=={'query','user','rank','repeat','top_video','top_author','top_valid'}
            n=len(record['query'])
            for key in ('query','user','rank'):
                assert record[key].shape==(n,) and np.issubdtype(record[key].dtype,np.integer)
            assert record['repeat'].shape==(n,) and record['repeat'].dtype==np.bool_
            for key in ('top_video','top_author'):
                assert record[key].shape==(n,20) and np.issubdtype(record[key].dtype,np.integer)
            assert record['top_valid'].shape==(n,20) and record['top_valid'].dtype==np.bool_
            users=record['user'];ranks=record['rank'];assert ((users>=0)&(users<len(counts))).all() and (ranks>=1).all()
            np.add.at(counts,users,1);np.add.at(sums,users,((ranks<=20)/np.log2(ranks+1))[:,None]);queries.append(record['query'])
        assert np.array_equal(counts,s['counts']) and np.array_equal(sums,s['sums'])
        if expected_ids is not None:
            actual=np.concatenate(queries) if queries else np.empty(0,dtype=np.int64)
            assert np.array_equal(actual,expected_ids[:s['offset']]) and s['offset']<=len(expected_ids)
    return v

def verify_delivery(folder,ident):
    folder=Path(folder);v=read(folder/'delivery.json',{})
    if not v:return {}
    seal=read(folder/'VALID-sealed.json');sealed=sha(folder/'VALID-sealed.json')
    assert v['identity']==ident and seal['identity']==ident and v['complete'] is True and v['seal_sha256']==sealed
    assert v['evaluations']==len(seal['plans']) and v['training_complete_sha256']==seal['training_complete_sha256']
    assert set(v['artifacts'])==expected_artifacts(seal['plans'],len(seal['plans']))
    state=verify_eval(folder/'eval.pt',ident,sealed)
    assert state['index']==len(seal['plans']) and state['evaluation'] is None and state['artifacts']==v['artifacts']
    return v

@torch.inference_mode()
def benchmark(model,data,config):
    """Fixed VALID inputs, actual resident and input-inclusive inference timing."""
    before=rng();model.eval();rows=[]
    def sync():
        if data.device.type=='cuda':torch.cuda.synchronize()
    try:
        for size in config['cost_batches']:
            chosen=np.resize(data.ids['valid'],size);batch=data.batch(chosen)
            for include_input in (False,True):
                latencies=[]
                for i in range(config['cost_warmup']+config['cost_repetitions']):
                    sync();tick=time.perf_counter()
                    b=data.batch(chosen) if include_input else batch
                    scores=model.scores(b,data,sampling_seed=91000020);sync()
                    elapsed=time.perf_counter()-tick
                    if i>=config['cost_warmup']:latencies.append(elapsed)
                rows.append(dict(batch=size,includes_input=include_input,repetitions=len(latencies),seconds=latencies,
                                 median_ms=float(np.median(latencies)*1000),samples_per_second=size/float(np.mean(latencies))))
        return dict(split='valid',rows=rows,device=str(data.device),TEST_used=False,noise=model.inference_noise,steps=model.inference_steps)
    finally:restore(before)

def run(a):
    p=read(HERE/'protocol.json');spec=p['cases'][a.case];out=Path(a.work)/a.case;out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if 'reuse' not in spec and not read(out/'complete.json',{}).get('complete'):
        code=Train(a).run()
        if code:return code
    completion=train_evidence(a,spec,p)
    from types import SimpleNamespace
    ident=identity(a.case,spec,spec['config'],SimpleNamespace(root=Path(a.data)))
    assert ident['data']==p['data_manifest_sha256']['author']
    plan=plans(a,spec,completion)
    seal=dict(identity=ident,plans=plan,training_complete_sha256=sha(source(a,spec)/'complete.json'),source=str(source(a,spec)),TEST_used=False)
    sp=out/'VALID-sealed.json'
    if sp.exists():assert read(sp)==seal
    else:dump(sp,seal)
    data=Inputs(a.data,a.device,spec['config']['history_length'],splits=('valid','test'))
    ep=out/'eval.pt';state=verify_eval(ep,ident,sha(sp),data.ids['test']) if ep.exists() else dict(identity=ident,seal_sha256=sha(sp),index=0,evaluation=None,artifacts={},rng=rng())
    restore(state['rng']);halt=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:halt.__setitem__(0,True))
    def stop():return halt[0] or time.monotonic()-start>a.seconds-120
    def checkpoint(ev):
        state.update(evaluation=ev,rng=rng());save(ep,state)
        progress=read(out/'progress.json',{})
        progress.update(time=time.time(),phase='test',evaluation_index=state['index'],evaluation_plans=len(plan),evaluation_offset=ev['offset'] if ev else 0,effective_batch=256,microbatch=256)
        dump(out/'progress.json',progress)
    while state['index']<len(plan):
        row=plan[state['index']];cp=source(a,spec)/row['checkpoint'];assert sha(cp)==row['checkpoint_sha256']
        v=torch.load(cp,map_location='cpu',weights_only=False);assert v['config']==spec['config'] and v['identity']==completion['identity']
        model=Model(data.meta,spec['config'],a.device,v['state']['stage'],spec['seed']);model.load_state_dict(v['model'])
        model.inference_noise=row['noise'];model.inference_steps=row['steps']
        result,ev=evaluate(model,data,'test',[row['b']],state['evaluation'],checkpoint,stop,micro=256,detail=True)
        if result is None:return 75
        metrics,per,requests=report(ev,data.meta['users']);label=row['name']
        for suffix,arrays in [('per-user',per),('per-request',requests)]:
            target=out/(label+'-'+suffix+'.npz');tmp=target.with_name(target.name+'.tmp')
            durable_write(target,lambda f:np.savez_compressed(f,**arrays));state['artifacts'][target.name]=sha(target)
        target=out/(label+'-test.json')
        costs=benchmark(model,data,p['reporting'])
        dump(target,dict(identity=ident,plan=row,selection_seal_sha256=sha(sp),training=completion['state'],parameters=model.cost(),result=result,metrics=metrics,cost=costs,source_checkpoint=str(cp)))
        state['artifacts'][target.name]=sha(target);state['index']+=1;state['evaluation']=None;checkpoint(None)
    for n,h in state['artifacts'].items():assert sha(out/n)==h
    dump(out/'delivery.json',dict(complete=True,identity=ident,seal_sha256=sha(sp),artifacts=state['artifacts'],training_reused=spec.get('reuse'),training_complete_sha256=sha(source(a,spec)/'complete.json'),evaluations=len(plan)))
    progress=read(out/'progress.json',{});progress.update(phase='complete',time=time.time());dump(out/'progress.json',progress)
    return 0

def main():
    q=argparse.ArgumentParser();q.add_argument('--case',required=True);q.add_argument('--data',required=True);q.add_argument('--work',required=True);q.add_argument('--reuse',required=True);q.add_argument('--seconds',type=float,default=13500);q.add_argument('--device',default='cuda');a=q.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    return run(a)
if __name__=='__main__':raise SystemExit(main())
