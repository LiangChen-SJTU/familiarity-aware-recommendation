"""Fetch the frozen author implementations required by KuaiRec and Yambda."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
YAMBDA_REV='dd6f3a19eef5866e346c3270e098baa641a44948'
def setup(dataset):
    if dataset=='yambda':
        from huggingface_hub import snapshot_download,hf_hub_download
        snapshot_download('yandex/yambda',repo_type='dataset',revision=YAMBDA_REV,allow_patterns=['benchmarks/**'],local_dir=ROOT/'yambda'/'official')
        metric='benchmarks/yambda/evaluation/metrics.py'
        source=hf_hub_download('yandex/yambda',metric,repo_type='dataset',revision='8d9639616d4d66f197e0d53d93f9656de0b36ff2')
        buffer=Path(source).read_bytes()
        assert hashlib.sha256(buffer).hexdigest()=='4744dc464e58be1e0b5677b96145894cf20268dbaa4122a864db1c007dbc6f9f'
        destination=ROOT/'yambda'/'official'/metric
        temporary=destination.with_suffix('.paper-metric.tmp')
        temporary.write_bytes(buffer)
        temporary.replace(destination)
    else:
        for name,item in json.loads((ROOT/'kuairec'/'author-sources.json').read_text()).items():
            path=ROOT/'kuairec'/'upstream'/name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']:continue
            data=urllib.request.urlopen(item['url'],timeout=60).read()
            assert hashlib.sha256(data).hexdigest()==item['sha256'],name
            path.write_bytes(data)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=['kuairec','yambda'])
    setup(p.parse_args().dataset)

