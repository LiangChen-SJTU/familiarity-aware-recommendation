"""FAIR batch construction with phase-specific request-index loading."""
from upstream.author_data import Inputs as BaseInputs,target_rank
from io_utils import HERE,read
class Inputs(BaseInputs):
    def __init__(self,root,device,history=50,splits=('train','valid')):
        expected=read(HERE/'protocol.json')['data_manifest_sha256']['author']
        super().__init__(root,device,splits=splits,expected_manifest_sha256=expected);assert history in (10,50);self.history=history
        assert bool((self.raw_video[1:]>self.raw_video[:-1]).all()),'stable top20 requires raw-video sorted catalog'
    def batch(self,ids):
        b=super().batch(ids)
        b['full_history_length']=b['length'].clone()
        if self.history==10:
            import torch
            pos=torch.arange(10,device=self.device)[None];length=b['length'].clamp(max=10)
            index=(b['length']-length)[:,None]+pos
            keep=pos<length[:,None]
            for k in ['sequence_video','sequence_author']:b[k]=torch.where(keep,b[k].gather(1,index.clamp(max=49)),0)
            b['length']=length
        return b
