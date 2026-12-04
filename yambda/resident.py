"""Keep deterministic ragged data on GPU; preserve the original worker sampler."""
import torch

class Ragged:
    def __init__(self,rows,device):
        lengths=torch.tensor([len(x) for x in rows],dtype=torch.long)
        self.maximum=int(lengths.max()) if len(rows) else 0
        self.lengths=lengths.to(device)
        self.offsets=torch.cat([torch.zeros(1,dtype=torch.long),lengths.cumsum(0)[:-1]]).to(device)
        self.values=torch.tensor([int(v) for row in rows for v in row],dtype=torch.long,device=device)
        self.columns=torch.arange(self.maximum,device=device)
    def select(self,indices):
        lengths=self.lengths[indices];mask=self.columns[None,:]<lengths[:,None]
        positions=(self.offsets[indices,None]+self.columns[None,:])[mask]
        return self.values[positions],lengths,mask

class Training:
    def __init__(self,cache,device):
        records=sorted(cache['train'].iter_rows(named=True),key=lambda r:int(r['uid']))
        self.users=torch.tensor([int(r['uid']) for r in records],device=device)
        self.items=Ragged([r['item_id'][:-1] for r in records],device)
        self.positives=Ragged([r['item_id'][1:] for r in records],device)
        self.flags=Ragged([cache['repeat_flags'][int(r['uid'])] for r in records],device)
        self.device=device
    def prepare(self,raw):
        users=raw['user.ids'].to(self.device,non_blocking=True)
        index=torch.searchsorted(self.users,users)
        items,lengths,_=self.items.select(index);positive,pl,_=self.positives.select(index);flags,fl,_=self.flags.select(index)
        return {'user.ids':users,'user.length':raw['user.length'].to(self.device,non_blocking=True),
                'item.ids':items,'item.length':lengths,'positive.ids':positive,'positive.length':pl,
                'negative.ids':raw['negative.ids'].to(self.device,non_blocking=True),
                'negative.length':raw['negative.length'].to(self.device,non_blocking=True),
                'arm.ids':flags,'arm.length':fl}

class Evaluation:
    def __init__(self,cache,device):
        targets={int(r['uid']):r['item_id'] for r in cache['targets'].iter_rows(named=True)}
        histories={int(r['uid']):r['item_id'] for r in cache['train'].iter_rows(named=True)}
        self.users=sorted(targets);self.targets=[targets[u] for u in self.users]
        self.seen=[cache['seen'][u] for u in self.users];self.device=device
        self.histories=Ragged([histories[u] for u in self.users],device)
        self.visited=Ragged(self.seen,device);self.catalog=cache['num_items']+1
    def batch(self,start,size=128):
        index=torch.arange(start,min(start+size,len(self.users)),device=self.device)
        items,lengths,_=self.histories.select(index)
        ids,_,valid=self.visited.select(index)
        rows=torch.arange(len(index),device=self.device)[:,None].expand_as(valid)[valid]
        mask=torch.zeros((len(index),self.catalog),dtype=torch.bool,device=self.device);mask[rows,ids]=True
        return {'item.ids':items,'item.length':lengths},mask

def allocated_bytes(obj):
    if torch.is_tensor(obj):return obj.numel()*obj.element_size()
    if hasattr(obj,'__dict__'):return sum(allocated_bytes(x) for x in vars(obj).values())
    return 0
