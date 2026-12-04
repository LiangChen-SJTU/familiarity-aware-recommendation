from pathlib import Path
import contextlib,hashlib,json,os,random
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
def read(p,default=None):return json.loads(Path(p).read_text(encoding='utf-8-sig')) if Path(p).exists() else default
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def durable_write(p,writer):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with q.open('wb') as stream:
        writer(stream);stream.flush();os.fsync(stream.fileno())
    os.replace(q,p)
    if os.name!='nt':
        fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
def dump(p,v):durable_write(p,lambda stream:stream.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')))
def save(p,v):durable_write(p,lambda stream:torch.save(v,stream))
def rng():return dict(py=random.getstate(),np=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore(v):
    random.setstate(v['py']);np.random.set_state(v['np']);torch.set_rng_state(v['torch'])
    if v['cuda']:torch.cuda.set_rng_state_all(v['cuda'])
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)
@contextlib.contextmanager
def isolated(s,device):
    before=rng();seed(int(s)%2**32)
    try:yield
    finally:restore(before)
def same(a,b):
    if torch.is_tensor(a):return torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
