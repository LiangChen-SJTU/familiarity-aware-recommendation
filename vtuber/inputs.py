"""VTuber input adapter for the existing sequence and independent-expert models."""
from pathlib import Path
import hashlib,json
import numpy as np
from data import Corpus
from sparse_active import Active

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class Inputs(Corpus):
    def __init__(self,path,cache):
        super().__init__(path);cache=Path(cache)
        meta=json.loads((cache/'ready.json').read_text(encoding='utf8'))
        assert meta['complete'] and meta['manifest_sha256']==sha(self.path/'manifest.json')
        for name,digest in meta['files'].items():assert sha(cache/name)==digest,name
        for name in ['ends','strict_repeat','window_repeat','popularity']:
            setattr(self,name,np.load(cache/(name+'.npy'),mmap_mode='r'))
        for split,rows in self.indices.items():
            self.indices[split]=rows[self.ends[rows]>self.offsets[self.u[rows]]]
        self.active=Active(self);self.cache_identity=sha(cache/'ready.json')

    def history(self,events,window=50):
        events=np.asarray(events,np.int64)
        seq=np.zeros((len(events),window),np.int64);ts=np.zeros_like(seq);length=np.empty(len(events),np.int64)
        for row,e in enumerate(events):
            end=int(self.ends[e]);start=max(int(self.offsets[self.u[e]]),end-window);n=end-start
            seq[row,:n]=self.i[start:end];ts[row,:n]=self.time[start:end];length[row]=n
        assert np.all((seq==0)|(ts<self.time[events,None]))
        return seq,ts,length

    def seen(self,event):
        return np.unique(self.i[self.offsets[self.u[event]]:self.ends[event]])
