"""TA-Rec author protocol: equal-capacity affine/nonlinear heads and direct MLP."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from source_model import namespace

class Backbone(nn.Module):
    def __init__(self,meta,cfg,device,ns):
        super().__init__();self.device=torch.device(device);self.head=cfg['head'];self.length=cfg['history_length'];d=cfg['d']
        self.core=ns['Tenc'](d,meta['input_video_vocabulary'],self.length,cfg['dropout'],'mlp1',self.device).to(device)
        self.author=nn.Embedding(meta['input_author_vocabulary'],d,device=device);nn.init.normal_(self.author.weight,0,1)
        width=cfg['head_width'];time_params=sum(p.numel() for p in self.core.step_mlp.parameters());target=(4*d+1)*width+d+time_params
        if self.head=='mlp':
            width=round((target-d)/(2*d+1));self.core.step_mlp=nn.Identity()
            self.core.diffuser=nn.Sequential(nn.Linear(d,width,device=device),nn.GELU(),nn.Linear(width,d,device=device))
        else:
            assert self.head in ('linear','nonlinear')
            self.core.diffuser_type='mlp2'
            self.core.diffuser=nn.Sequential(nn.Linear(3*d,width,device=device),nn.Identity() if self.head=='linear' else nn.GELU(),nn.Linear(width,d,device=device))
        self.generator_parameters=sum(p.numel() for p in self.core.diffuser.parameters())+sum(p.numel() for p in self.core.step_mlp.parameters())
        assert abs(self.generator_parameters-target)/target<.01
    def embedding(self,v,a):return (self.core.item_embeddings(v)+self.author(a))/math.sqrt(2)
    def catalog(self,data):return self.embedding(data.catv,data.cata)
    def history(self,b,p=0.):
        c=self.core;sv=b['sequence_video'];sa=b['sequence_author']
        z=self.embedding(sv,sa)+c.positional_embeddings(torch.arange(self.length,device=self.device))
        mask=sv.ne(0).float().unsqueeze(-1);seq=c.emb_dropout(z)*mask
        ff=c.feed_forward(c.ln_2(c.mh_attn(c.ln_1(seq),seq)))*mask
        h=c.ln_3(ff)[torch.arange(len(sv),device=self.device),b['length']-1]
        if p:
            keep=((torch.sign(torch.rand(len(h))-p)+1)/2).to(self.device).unsqueeze(1)
            h=h*keep+c.none_embedding(torch.tensor([0],device=self.device))*(1-keep)
        return h

def sample(net,diff,h,steps):
    """Actual denoising calls K; K2 reproduces the pinned author's source sampler."""
    assert steps in (1,2,4,8);T=diff.timesteps;c=net.core
    x=torch.randn_like(h);nodes=[T] if steps==1 else [round(T*(steps-1-i)/(steps-1)) for i in range(steps)]
    indices=[max(t-1,0) for t in reversed(nodes)]
    alpha=diff.alphas_cumprod[indices];previous=F.pad(alpha[:-1],(1,0),value=1.)
    coef1=previous.sqrt()-(1-previous).sqrt()/(1/alpha-1).sqrt()
    coef2=(1-previous).sqrt()/(1-alpha).sqrt()
    for i,timestep in enumerate(nodes):
        t=torch.full((len(h),),timestep,device=h.device,dtype=torch.long)
        clean=(1+diff.w)*c(x,h,t)-diff.w*c.forward_uncon(x,t)
        n=steps-1-i;x=coef1[n]*clean+coef2[n]*x
        if n:x=x+diff.posterior_variance[n].sqrt()*torch.randn_like(x)
    return x

class AuthorDiffusion(nn.Module):
    def __init__(self,meta,cfg,device,stage='pretrain'):
        super().__init__();self.cfg=copy.deepcopy(cfg);self.stage=stage;self.device=torch.device(device)
        ns,self.diff,self.opts=namespace(cfg,device,stage)
        self.net=Backbone(meta,cfg,device,ns);self.reference=None;self.pair_step=0;self.pair_seed=42;self.sampling_steps=cfg['primary_steps']
        if stage=='finetune':
            self.reference=copy.deepcopy(self.net).requires_grad_(False).eval()
    def train(self,mode=True):
        super().train(mode)
        if self.reference is not None:self.reference.eval()
        return self
    def initialize_finetune(self,pretrain):
        assert self.stage=='finetune'
        state={k[4:]:v for k,v in pretrain.items() if k.startswith('net.')}
        self.net.load_state_dict(state,strict=True);self.reference.load_state_dict(state,strict=True)
    def paired_history(self,b):
        devices=[self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed((self.pair_seed+70000019+100003*self.pair_step)%2**32)
            if devices:torch.cuda.manual_seed_all((self.pair_seed+70000019+100003*self.pair_step)%2**32)
            return self.net.history(b,self.opts['p'])
    def loss_scalar(self,b,data):
        n=self.net;table=n.catalog(data);h=self.paired_history(b)
        if self.cfg['head']=='mlp':
            scores=n.core.diffuser(h)@table.T
            return F.cross_entropy(scores.masked_fill(~b['candidates'],-torch.inf),b['target'])
        x=table[b['target']]
        neg=torch.multinomial(b['candidates'].float(),1).squeeze(1) if self.stage=='finetune' else None
        t=torch.randint(0,self.opts['timesteps'],(len(x),),device=self.device)
        if self.stage=='pretrain':return self.diff.p_losses(n.core,x,h,t,self.opts['lambda_con'])
        return self.opts.get('apa_weight',1.)*self.diff.p_losses(n.core,self.reference.core,x,table[neg],h,t,loss_type='l2')
    @torch.no_grad()
    def scores(self,b,data):
        h=self.net.history(b,0.)
        x=self.net.core.diffuser(h) if self.cfg['head']=='mlp' else sample(self.net,self.diff,h,self.sampling_steps)
        return x@self.net.catalog(data).T
    def parameter_cost(self):
        return dict(serving=sum(p.numel() for p in self.net.parameters()),generator=self.net.generator_parameters,training_total=sum(p.numel() for p in self.parameters()),reference=sum(p.numel() for p in self.reference.parameters()) if self.reference is not None else 0)

def create_model(meta,cfg,protocol,device):
    assert protocol=='author';return AuthorDiffusion(meta,cfg,device)
