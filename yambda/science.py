"""Original SASRec architecture and sampler; arm labels from causal full prefixes."""
import numpy as np
import torch
from model import SASRecEncoder
from data import TrainDataset

def repeat_flags(sequence):
    seen=set();flags=[]
    for item in sequence:
        flags.append(int(item) in seen);seen.add(int(item))
    return np.asarray(flags,dtype=bool)

class ArmDataset(TrainDataset):
    repeats=None
    def __getitem__(self,index):
        row=super().__getitem__(index);flags=self.repeats[int(row['user.ids'][0])]
        assert len(flags)==row['positive.length']
        row['arm.ids']=list(map(int,flags));row['arm.length']=len(flags)
        return row

class ArmSASRec(SASRecEncoder):
    def __init__(self,*args,arm='U',**kwargs):
        super().__init__(*args,**kwargs);assert arm in ['U','R','E'];self.arm=arm
    def forward(self,batch):
        if not self.training or self.arm=='U':return super().forward(batch)
        hidden,valid=self._apply_sequential_encoder(batch['item.ids'],batch['item.length']);hidden=hidden[valid]
        positive=(hidden*self._item_embeddings(batch['positive.ids'])).sum(-1)
        negative=(hidden*self._item_embeddings(batch['negative.ids'])).sum(-1)
        selected=batch['arm.ids'].bool()
        if self.arm=='E':selected=~selected
        loss=torch.nn.functional.binary_cross_entropy_with_logits(torch.cat([positive,negative]),torch.cat([torch.ones_like(positive),torch.zeros_like(negative)]),reduction='none')
        return (loss*torch.cat([selected,selected])).mean()

def make_cache(raw,cutoff_stage,source_data):
    import polars as pl
    from yambda.constants import Constants
    from yambda.processing.timesplit import sequential_split_train_val_test
    val_size=Constants.VAL_SIZE if cutoff_stage=='valid' else 0
    assert cutoff_stage in ['valid','full']
    df=pl.scan_parquet(raw)
    data=source_data.preprocess(df,'listens',val_size=val_size,max_seq_len=200)
    train=data.train.collect(engine='streaming')
    filtered=df.select('uid',pl.col('item_id','timestamp').list.gather(pl.col('played_ratio_pct').list.eval(pl.arg_where(pl.element()>=Constants.TRACK_LISTEN_THRESHOLD)))).filter(pl.col('item_id').list.len()>0)
    whole,_,_=sequential_split_train_val_test(filtered,Constants.TEST_TIMESTAMP,val_size=val_size,drop_non_train_items=False)
    whole=whole.select('uid','item_id').collect(engine='streaming')
    suffix={int(row['uid']):row['item_id'] for row in train.iter_rows(named=True)}
    repeats={};seen={};prefix_counts={}
    for row in whole.iter_rows(named=True):
        uid=int(row['uid']);raw_ids=row['item_id'];mapped=np.asarray([data.item_id_to_idx[int(x)] for x in raw_ids],dtype=np.int64)
        assert mapped[-200:].tolist()==suffix[uid]
        flags=repeat_flags(mapped);repeats[uid]=flags[max(0,len(mapped)-200)+1:]
        seen[uid]=np.unique(mapped);prefix_counts[uid]=dict(events=len(mapped),repeats=int(flags.sum()))
    target=(data.validation if cutoff_stage=='valid' else data.test).collect(engine='streaming')
    return dict(stage=cutoff_stage,train=train,targets=target,repeat_flags=repeats,seen=seen,prefix_counts=prefix_counts,
                mapping=data.item_id_to_idx,num_items=data.num_items,window=200,val_size=val_size,
                evaluation='one frozen TRAIN query per user; one-day targets; no target-day updates',training='source last200 sequence, source one uniform negative per position')

def conditional_top(scores,seen,k=100):
    repeat=scores.masked_fill(~seen,-torch.inf);explore=scores.masked_fill(seen,-torch.inf)
    zr=torch.logsumexp(repeat,dim=1);ze=torch.logsumexp(explore,dim=1)
    # Training histories are nonempty. Padding0 remains in source catalogue.
    assert torch.isfinite(zr).all() and torch.isfinite(ze).all()
    rv,ri=repeat.topk(k,dim=1);ev,ei=explore.topk(k,dim=1)
    return dict(r_ids=ri,r_logp=rv-zr[:,None],e_ids=ei,e_logp=ev-ze[:,None],gate_logodds=zr-ze)

def merge(r_ids,r_logp,e_ids,e_logp,gate_logodds,bias,k=100):
    z=gate_logodds+bias
    scores=torch.cat([r_logp+torch.nn.functional.logsigmoid(z)[:,None],e_logp+torch.nn.functional.logsigmoid(-z)[:,None]],dim=1)
    ids=torch.cat([r_ids,e_ids],dim=1);values,order=scores.topk(k,dim=1)
    return ids.gather(1,order),values
