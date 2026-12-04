"""Author-informed SASRec, exact full-catalog softmax and causal cached inputs."""
from pathlib import Path
import json,hashlib,io
import math
import numpy as np
import torch
from torch import nn

class Inputs:
    def __init__(self,root,device,splits=('train','valid','test'),expected_manifest_sha256=None):
        self.root=Path(root);self.cache=self.root/'cache';self.device=torch.device(device)
        manifest_bytes=(self.root/'tensor-manifest.json').read_bytes()
        if expected_manifest_sha256 is not None:
            assert hashlib.sha256(manifest_bytes).hexdigest()==expected_manifest_sha256,'data generation changed at input reader'
        self.meta=json.loads(manifest_bytes)
        self.queries=np.load(self.cache/'queries.npy',mmap_mode='r')
        def load(name,dtype=torch.long):
            return torch.as_tensor(np.array(np.load(self.cache/(name+'.npy'),mmap_mode='r')),dtype=dtype,device=self.device)
        self.times=load('times');self.qtime=load('query_time_index');self.target=load('query_target_index')
        self.user=torch.tensor(self.queries['user'].copy(),dtype=torch.long,device=self.device)
        self.hend=torch.tensor(self.queries['history_end'].copy(),dtype=torch.long,device=self.device)
        self.hstart=torch.tensor(self.queries['history_start'].copy(),dtype=torch.long,device=self.device)
        self.seqv=load('history_video_tokens');self.seqa=load('history_author_tokens')
        self.catv=load('catalog_video_tokens');self.cata=load('catalog_author_tokens');self.raw_video=load('warm_video_ids')
        self.cata_raw=load('video_author_index')[self.raw_video]
        self.unique_authors,self.author_inverse=torch.unique(self.cata_raw,sorted=True,return_inverse=True)
        self.first=load('catalog_first_time');self.seen=load('user_video_first_time',torch.int32)
        self.exposure_author_first=load('user_author_first_exposure',torch.int32)
        self.keys=load('effective_pair_time_keys');self.starts=load('pair_start_offsets',torch.int32)
        self.positions=torch.arange(50,device=self.device)
        self.NT=len(self.times);self.NA=self.meta['authors']
        assert set(splits)<= {'train','valid','test'}
        self.ids={s:self.read_index(s) for s in splits}

    def read_index(self,split):
        name=split+'_query_ids.npy';raw=(self.cache/name).read_bytes();expected=self.meta['cache_files'][name]
        assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],('request index changed',split)
        # Hash and parse the same bytes, including on TEST restart after its seal.
        result=np.load(io.BytesIO(raw),allow_pickle=False)
        assert result.ndim==1 and np.issubdtype(result.dtype,np.integer)
        return result

    @torch.no_grad()
    def batch(self,ids):
        ix=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        u=self.user[ix];qt=self.qtime[ix];he=self.hend[ix];hs=self.hstart[ix]
        length=torch.clamp(he-hs,max=50);keep=self.positions[None,:]<length[:,None]
        hi=he[:,None]-length[:,None]+self.positions[None,:]
        hi=torch.clamp(hi,max=len(self.seqv)-1)
        sv=torch.where(keep,self.seqv[hi],0);sa=torch.where(keep,self.seqa[hi],0)
        empty=length==0;sv[empty,0]=2;sa[empty,0]=2
        length=torch.clamp(length,min=1)
        pair=u[:,None]*self.NA+self.unique_authors[None,:]
        upper=torch.searchsorted(self.keys,(pair*self.NT+qt[:,None]).contiguous())
        lower=self.starts[u[:,None],self.unique_authors[None,:]].long()
        count=upper-lower;known=count>0
        last_tid=self.keys[torch.clamp(upper-1,min=0)]%self.NT
        days=(self.times[qt,None]-self.times[last_tid]).float()/(86400*1e9)
        recency=torch.where(known,torch.exp(-days/7),0.)
        features=torch.stack([known.float(),torch.log1p(count.float()),recency],dim=-1)[:,self.author_inverse,:]
        candidates=(self.first[None,:]<qt[:,None])&(self.seen[u].long()>=qt[:,None])
        repeat=(features[:,:,0]>0)&candidates
        target=self.target[ix]
        assert bool(candidates.gather(1,target[:,None]).all())
        return dict(ids=ix,user=u,sequence_video=sv,sequence_author=sa,length=length,features=features,candidates=candidates,repeat=repeat,target=target)

class SASRec(nn.Module):
    def __init__(self,nv,na):
        super().__init__()
        self.video=nn.Embedding(nv,64,padding_idx=0);self.author=nn.Embedding(na,64,padding_idx=0)
        self.position=nn.Embedding(50,64);self.dropout=nn.Dropout(.2)
        layer=nn.TransformerEncoderLayer(64,2,256,.2,activation='relu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(64);self.familiarity=nn.Linear(3,1,bias=False)
        self.register_buffer('causal',torch.triu(torch.ones(50,50,dtype=torch.bool),diagonal=1),persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.ndim>1:nn.init.xavier_uniform_(p)
        with torch.no_grad():self.video.weight[0].zero_();self.author.weight[0].zero_()

    def forward(self,batch,inputs):
        v,a=batch['sequence_video'],batch['sequence_author']
        x=self.video(v)+self.author(a)+self.position.weight[None,:,:]
        x=self.encoder(self.dropout(x),mask=self.causal,src_key_padding_mask=(v==0))
        h=self.norm(x[torch.arange(len(v),device=v.device),batch['length']-1])
        item=self.video(inputs.catv)+self.author(inputs.cata)
        scores=h@item.T+self.familiarity(batch['features']).squeeze(-1)
        return scores.masked_fill(~batch['candidates'],-torch.inf)

def support(batch,arm):
    if arm=='U':return batch['candidates']
    return batch['repeat'] if arm=='R' else batch['candidates']&~batch['repeat']

def exact_loss(model,inputs,batch,arm):
    scores=model(batch,inputs).masked_fill(~support(batch,arm),-torch.inf)
    assert bool(support(batch,arm).gather(1,batch['target'][:,None]).all())
    return torch.nn.functional.cross_entropy(scores,batch['target'],reduction='sum')

def probabilities(scores,mask):
    # Empty branches return zero probability; allocation is handled by merge().
    masked=scores.masked_fill(~mask,-torch.inf)
    z=torch.logsumexp(masked,dim=1,keepdim=True)
    return torch.where(mask,torch.exp(masked-torch.where(torch.isfinite(z),z,0)),0.)

def log_probabilities(scores,mask):
    masked=scores.masked_fill(~mask,-torch.inf)
    z=torch.logsumexp(masked,dim=1,keepdim=True)
    return masked-torch.where(torch.isfinite(z),z,0.)

def merge_log(lr,le,repeat,candidates,alpha):
    r=repeat.any(1);e=(candidates&~repeat).any(1)
    a=torch.full((len(lr),),float(alpha),dtype=lr.dtype,device=lr.device)
    a=torch.where(~r,0.,torch.where(~e,1.,a))
    # log(0) explicitly represents zero mass, including raw-ID endpoint ties.
    return torch.where(repeat,lr+torch.log(a[:,None]),le+torch.log1p(-a[:,None]))

def merge(pr,pe,repeat,candidates,alpha):
    r=repeat.any(1);e=(candidates&~repeat).any(1)
    a=torch.full((len(pr),),float(alpha),dtype=pr.dtype,device=pr.device)
    a=torch.where(~r,0.,torch.where(~e,1.,a))
    return a[:,None]*pr+(1-a[:,None])*pe

def target_rank(scores,batch,raw_video):
    score=scores.gather(1,batch['target'][:,None])
    raw_target=raw_video[batch['target']]
    ahead=((scores>score)|((scores==score)&(raw_video[None,:]<raw_target[:,None])))&batch['candidates']
    return 1+ahead.sum(1)

def grids():
    return [0.]+[1/(1+math.exp(-(-6+j*.25))) for j in range(49)]+[1.]
