"""Frozen reference encoders with explicit independent conditional-arm adaptation."""
from pathlib import Path
import importlib.util, sys, types, enum
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent

class SequentialRecommender(nn.Module):
    def __init__(self,config,dataset):
        super().__init__();self.n_items=dataset.item_num;self.max_seq_length=16
        self.USER_ID='user_id';self.ITEM_ID='item_id';self.ITEM_SEQ='item_id_list'
        self.ITEM_SEQ_LEN='item_length';self.POS_ITEM_ID='item_id';self.NEG_ITEM_ID='neg_item_id'
    def gather_indexes(self,output,index):
        return output[torch.arange(len(index),device=output.device),index]
    def get_attention_mask(self,seq,bidirectional=False):
        keep=(seq>0)[:,None,None,:]
        if not bidirectional:
            keep=keep & torch.tril(torch.ones((seq.shape[1],seq.shape[1]),device=seq.device,dtype=torch.bool))[None,None]
        return (~keep).to(next(self.parameters()).dtype)*-10000.

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def install():
    for name in ['recbole','recbole.model','recbole.utils','recbole.model.abstract_recommender']:
        sys.modules[name]=types.ModuleType(name)
    sys.modules['recbole.model.abstract_recommender'].SequentialRecommender=SequentialRecommender
    class FeatureType(enum.Enum):TOKEN=1;FLOAT=2;TOKEN_SEQ=3;FLOAT_SEQ=4
    class FeatureSource(enum.Enum):USER=1;ITEM=2;INTERACTION=3;USER_ID=4;ITEM_ID=5
    sys.modules['recbole.utils'].FeatureType=FeatureType;sys.modules['recbole.utils'].FeatureSource=FeatureSource
    load('recbole.model.loss',ROOT/'vendor/loss.py')

install()

class Expert(nn.Module):
    def __init__(self,family,users,items,arm,config):
        super().__init__();assert arm in ('return','explore');self.arm=arm;self.family=family
        c=dict(embedding_size=64,hidden_size=64,n_layers=1,n_heads=4,inner_size=256,
          dropout_probs=[0.,0.],device='cpu',loss_type='CE',step=1,weight=.5,reg_weight=[0.,0.],
          pooling_type='average',hidden_dropout_prob=0.,attn_dropout_prob=0.,hidden_act='gelu',
          layer_norm_eps=1e-12,initializer_range=.02)
        if family=='gcsan':c['reg_weight']=0.
        if family=='fmlprec':
            source=load('pool_fmlprec',ROOT/'vendor/official_baselines.py')
            self.native=source.FMLPRec(items+1,64,50,dropout=0.,num_blocks=1)
        else:
            source=load('pool_'+family,ROOT/'vendor'/(family+'.py'))
            ds=types.SimpleNamespace(item_num=items+1,user_num=users,num=lambda k: users if k=='user_id' else items+1)
            self.native=getattr(source,dict(narm='NARM',stamp='STAMP',srgnn='SRGNN',gcsan='GCSAN',hgn='HGN')[family])(c,ds)
        # Fixed padding extension; never expose a learned padding item as history.
        with torch.no_grad():self.native.item_embedding.weight[0].zero_()

    def scores(self,sequence,items,users):
        self.native.device=sequence.device
        lengths=(sequence>0).sum(1);assert bool((lengths>0).all())
        if self.family=='fmlprec':h=self.native._vector(sequence)
        elif self.family=='hgn':h=self.native(sequence,users)
        else:h=self.native(sequence,lengths)
        emb=self.native.item_embedding_for_prediction if self.family=='hgn' else self.native.item_embedding
        return h @ emb(items).T

    def log_prob(self,sequence,items,active,seen,users):
        support=active & (seen if self.arm=='return' else ~seen)
        logits=self.scores(sequence,items,users)
        has=support.any(1);safe=support.clone();safe[~has,0]=True
        logp=F.log_softmax(logits.masked_fill(~safe,-torch.inf),1)
        return logp.masked_fill(~support,-torch.inf)

    def loss(self,sequence,items,active,seen,users,targets):
        selected=seen.gather(1,targets[:,None]).squeeze(1)
        if self.arm=='explore':selected=~selected
        # Evaluate only selected rows: no 0*infinity and no other-arm gradients.
        if not bool(selected.any()):return sum(p.sum()*0 for p in self.parameters())
        logp=self.log_prob(sequence[selected],items,active[selected],seen[selected],users[selected])
        values=-logp.gather(1,targets[selected,None]).squeeze(1)
        return values.sum()/len(targets)

    def clip(self,norm):return torch.nn.utils.clip_grad_norm_(self.parameters(),norm)
