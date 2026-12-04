"""Train the two conditional experts and select the mixture on VALID."""
import argparse,json
from pathlib import Path
from engine import Data,train_expert,mix,sha
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',required=True);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();d=Data(a.assets,a.device);root=Path(__file__).parent
    cfg=json.loads((root/'config.json').read_text())
    def progress(phase,**fields):print(phase,fields,flush=True)
    paths=[train_expert(f,g,d,a.output,progress,sha(root/'engine.py'),cfg,a.seed) for f,g in [('narm','return'),('hgn','explore')]]
    mix(*paths,d,a.output,'narm-hgn')

