"""Exact probability ensemble over complete candidates, then VALID calibration."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch

from experiment import evaluate,calibrate,metrics,npz_save,dump
from networks import Network,conditional
from datasets import Dataset
from inputs import sha
class Ensemble(torch.nn.Module):
    def __init__(self,members):super().__init__();self.members=torch.nn.ModuleList(members)
    def scores(self,b):
        a,c=[conditional(m.scores(b),b['active']) for m in self.members]
        return torch.logaddexp(a,c)-np.log(2.)
def main():
    p=argparse.ArgumentParser()
    for k in ['assets','cache','unified','auxiliary','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    d=Dataset('vtuber',a.assets,a.cache,'cuda' if torch.cuda.is_available() else 'cpu');members=[];proofs=[]
    for root in [Path(a.unified),Path(a.auxiliary)]:
        r=json.loads((root/'complete.json').read_text());assert r['complete'] and sha(root/'best.pt')==r['selected_checkpoint_sha256']
        x=torch.load(root/'best.pt',map_location='cpu',weights_only=False);assert x['identity']==r['identity'];assert r['identity']['dataset']=='vtuber' and r['identity']['family']=='sasrec' and r['identity']['mode']=='unified' and r['identity']['data']==d.identity
        m=Network('sasrec',d).to(d.device);m.load_state_dict(x['model']);members.append(m);proofs.append(r)
    assert proofs[0]['identity']['seed']==proofs[1]['identity']['seed']
    assert proofs[0]['identity'].get('member_seed',proofs[0]['identity']['seed'])!=proofs[1]['identity']['member_seed']
    identity=dict(models=[x['selected_checkpoint_sha256'] for x in proofs],data=d.identity,seed=proofs[0]['identity']['seed'],freeze=sha(Path(__file__).parent/'freeze.json'))
    if (out/'complete.json').exists():
        completed=json.loads((out/'complete.json').read_text());assert completed['identity']==identity
        for name,key in [('valid.npz','valid_sha'),('test.npz','test_sha'),('selection.json','selection_sha')]:assert sha(out/name)==completed[key]
        return
    m=Ensemble(members);v=evaluate(m,d,'valid','unified');npz_save(out/'valid.npz',**v)
    # Freeze alpha using VALID before loading TEST rows.
    from experiment import merged
    trials=[dict(alpha=float(x),quality=merged(v,v,float(x))['overall']['NDCG@20']) for x in np.arange(1,50)/50]
    choice=max(trials,key=lambda r:(r['quality'],-abs(r['alpha']-.5),-r['alpha']))
    dump(out/'selection.json',dict(identity=identity,selected=choice,trials=trials,test_used=False))
    t=evaluate(m,d,'test','unified');npz_save(out/'test.npz',**t)
    dump(out/'complete.json',dict(complete=True,identity=identity,parameters=sum(p.numel() for p in m.parameters()),models=2,
        uncalibrated=dict(valid=metrics(v['rank'],v['repeat']),test=metrics(t['rank'],t['repeat'])),
        calibrated=dict(selected_alpha=choice['alpha'],valid=merged(v,v,choice['alpha']),test=merged(t,t,choice['alpha'])),
        valid_sha=sha(out/'valid.npz'),test_sha=sha(out/'test.npz'),selection_sha=sha(out/'selection.json'),test_used_for_selection=False))
if __name__=='__main__':main()
