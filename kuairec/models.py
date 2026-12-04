"""Frozen FAIR model plus explicit loss and parameter-matched head interventions."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from legacy_models import Model as LegacyModel
from io_utils import isolated

class Model(LegacyModel):
    def __init__(self,meta,cfg,device='cpu',stage='single',seed=42):
        super().__init__(meta,cfg,device,stage,seed)
        self.inference_noise='full';self.inference_steps=2
        if cfg.get('deterministic_head'):
            assert cfg['objective']=='ta_ce_only' and self.reference is None
            removed=sum(p.numel() for module in [self.core.diffuser,self.core.step_mlp] for p in module.parameters())
            del self.core.diffuser;del self.core.step_mlp
            # 64*384 + 384 + 384*64 = 49,536; same 64-null embedding as TA.
            with isolated(seed+92203,self.device):
                self.det_head=nn.Sequential(nn.Linear(64,384),nn.GELU(),nn.Linear(384,64,bias=False)).to(device)
            assert sum(p.numel() for p in self.det_head.parameters())==removed,(removed,'head parameter mismatch')
    def cost(self):
        result=super().cost()
        unused=sum(p.numel() for module in [self.core.emb_mlp,self.core.diff_mlp] for p in module.parameters())
        parameters=[(n,p) for n,p in self.named_parameters() if p.requires_grad]
        with torch.inference_mode(False),torch.enable_grad():
            h=torch.ones(2,64,device=self.device)
            prediction=self.sample(h,torch.tensor([0,1],device=self.device),90231)
            gradients=torch.autograd.grad(prediction.sum(),[p for _,p in parameters],allow_unused=True)
        connected=[n for (n,p),g in zip(parameters,gradients) if g is not None]
        count=sum(p.numel() for (n,p),g in zip(parameters,gradients) if g is not None)
        result.update(unused_core_parameters=unused,active_trainable=result['trainable']-unused,
                      active_serving=result['serving']-unused,prediction_active=count,prediction_connected=connected)
        return result
    def deterministic_prediction(self,h):
        # The existing conditional null vector is also the output bias: 49,600
        # unique trainable parameters participate in both training and inference.
        return self.det_head(h)+self.core.none_embedding.weight
    def loss(self,b,data):
        cfg=self.cfg
        if cfg.get('deterministic_head'):
            return F.cross_entropy(self.ranking(self.deterministic_prediction(self.training_history(b)),b,data),b['target'])
        if cfg['objective']!='components':return super().loss(b,data)
        h=self.training_history(b);table=self.table(data);x=table[b['target']];w=cfg['loss_weights']
        # Removal of a loss never advances another loss's random stream.
        base=self.training_seed+170000021+100003*self.step
        with isolated(base,self.device):t=torch.randint(0,self.opts['timesteps'],(len(h),),device=h.device)
        terms={}
        if self.stage=='pretrain' and (w['mse'] or w['tcr']):
            with isolated(base+31,self.device):z=self.diff.q_sample(x,t,noise=torch.randn_like(x))
            pred=self.core(z,h,t)
            terms['mse']=F.mse_loss(x,pred)
            if w['tcr']:
                previous=self.diff.posterior_mean_coef1[t,None]*pred+self.diff.posterior_mean_coef2[t,None]*z
                terms['tcr']=F.mse_loss(self.core(previous,h,t-1),pred)
        if self.stage=='finetune' and w['apa']:
            with isolated(base+47,self.device):
                neg=torch.multinomial(b['candidates'].float(),1).squeeze(1)
                terms['apa']=self.diff.p_losses(self.core,self.reference,x,table[neg],h,t,loss_type='l2')
        if w['ce']:
            with isolated(base+67,self.device):z=self.diff.q_sample(x,t,noise=torch.randn_like(x))
            terms['ce']=F.cross_entropy(self.ranking(self.core(z,h,t),b,data),b['target'])
        assert terms and any(w[k]>0 for k in terms)
        return sum(w[k]*v for k,v in terms.items())
    def sample(self,h,ids,sampling_seed,zero_noise=False):
        if self.cfg.get('deterministic_head'):return self.deterministic_prediction(h)
        noise='none' if zero_noise else self.inference_noise;k=self.inference_steps
        if k==2 and noise in ('full','none'):
            return super().sample(h,ids,sampling_seed,noise=='none')
        assert noise in ('full','none','initial','reverse') and k in (1,2,4)
        assert k==2 or noise=='none'
        d=self.diff;T=d.timesteps
        indices=torch.linspace(0,T-1,k,device=h.device).round().long() if k>1 else torch.tensor([T-1],device=h.device)
        nodes=torch.linspace(T,0,k).round().long().tolist() if k>1 else [T]
        alpha=d.alphas_cumprod[indices];prev=F.pad(alpha[:-1],(1,0),value=1.)
        c1=prev.sqrt()-(1-prev).sqrt()/(1/alpha-1).sqrt();c2=(1-prev).sqrt()/(1-alpha).sqrt()
        x=self.query_noise(ids,sampling_seed,0) if noise in ('full','initial') else torch.zeros_like(h)
        for i,t in enumerate(nodes):
            n=k-1-i;step=torch.full((len(h),),t,device=h.device,dtype=torch.long)
            clean=(1+d.w)*self.core(x,h,step)-d.w*self.core.forward_uncon(x,step)
            x=c1[n]*clean+c2[n]*x
            if n and noise in ('full','reverse'):x=x+d.posterior_variance[n].sqrt()*self.query_noise(ids,sampling_seed,i+1)
        return x

