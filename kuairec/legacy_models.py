"""Matched author-aware encoders, scoring ablations, and explicit TA objectives."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from upstream.matrix_models import Model as Matrix,conditional
from upstream.head_models import Backbone
from source_model import namespace
from io_utils import isolated

class Model(nn.Module):
    def __init__(self,meta,cfg,device='cpu',stage='single',seed=42):
        super().__init__();self.cfg=copy.deepcopy(cfg);self.device=torch.device(device);self.stage=stage;self.step=0;self.training_seed=seed
        backbone=cfg['encoder'] if cfg['encoder'] in ['sasrec','gru'] else 'sasrec'
        with isolated(seed,self.device):self.base=Matrix(meta,backbone,'U').to(device)
        # Optional modules are always initialized before switches, pairing all common tensors.
        with isolated(seed+1103,self.device):
            self.mlp=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64)).to(device)
            self.projection_R=nn.Linear(64,64,bias=False).to(device);self.projection_E=nn.Linear(64,64,bias=False).to(device)
            with torch.no_grad():
                self.projection_R.weight.copy_(torch.eye(64,device=device));self.projection_E.weight.copy_(torch.eye(64,device=device))
        self.core=None;self.reference=None;self.diff=None
        if cfg['predictor']=='ta' or cfg['encoder']=='tenc':
            ns,self.diff,self.opts=namespace(cfg,device,'pretrain' if stage=='single' else stage)
            with isolated(seed+2203,self.device):
                self.core=ns['Tenc'](64,meta['input_video_vocabulary'],cfg['history_length'],cfg['dropout'],'mlp1',self.device).to(device)
                self.core.diffuser_type='mlp2';self.core.diffuser=nn.Sequential(nn.Linear(192,128),nn.Identity(),nn.Linear(128,64)).to(device)
                if cfg['encoder']=='tenc':
                    self.tenc_author=nn.Embedding(meta['input_author_vocabulary'],64,device=device);nn.init.normal_(self.tenc_author.weight,0,1)
            del self.core.s_fc
            if cfg['encoder']!='tenc':
                for name in ['item_embeddings','positional_embeddings','emb_dropout','ln_1','ln_2','ln_3','mh_attn','feed_forward']:delattr(self.core,name)
            if cfg['predictor']!='ta':
                del self.core.diffuser;del self.core.step_mlp;del self.core.none_embedding
        # Freeze unused allocated modules: no untrained ranking additions are advertised for TA anchor.
        self.mlp.requires_grad_(cfg['predictor']=='mlp')
        self.projection_R.requires_grad_(cfg['score'] in ['L','P'] and cfg['projection'])
        self.projection_E.requires_grad_(cfg['score'] in ['L','P'] and cfg['projection'])
        self.base.familiarity.requires_grad_(cfg['candidate_features']);self.base.gate.requires_grad_(cfg['request_gate'])
        self.base.item_bias.requires_grad_(cfg['bias']);self.base.author_bias.requires_grad_(cfg['bias'])
        if cfg['tied'] or cfg['encoder']=='tenc':self.base.out_video.requires_grad_(False);self.base.out_author.requires_grad_(False)
        if cfg['encoder']=='tenc':
            for name in ['video','author','encoder','position','norm']:getattr(self.base,name).requires_grad_(False)
        if cfg['predictor']=='ta' and stage=='finetune' and cfg['objective']!='ta_ce_only':
            self.reference=copy.deepcopy(self.core).requires_grad_(False).eval()
    def train(self,mode=True):
        super().train(mode)
        if self.reference is not None:self.reference.eval()
        return self
    def table(self,data):
        if self.cfg['encoder']=='tenc':return (self.core.item_embeddings(data.catv)+self.tenc_author(data.cata))/math.sqrt(2)
        v,a=(self.base.video,self.base.author) if self.cfg['tied'] else (self.base.out_video,self.base.out_author)
        return v(data.catv)+a(data.cata)
    def encode(self,b):
        if self.cfg['encoder']=='tenc':
            c=self.core;sv=b['sequence_video'];x=(c.item_embeddings(sv)+self.tenc_author(b['sequence_author']))/math.sqrt(2)
            x=x+c.positional_embeddings(torch.arange(x.shape[1],device=x.device));mask=sv.ne(0).unsqueeze(-1)
            x=c.emb_dropout(x)*mask;x=c.feed_forward(c.ln_2(c.mh_attn(c.ln_1(x),x)))*mask
            return c.ln_3(x)[torch.arange(len(x),device=x.device),b['length']-1]
        base=self.base;x=base.video(b['sequence_video'])+base.author(b['sequence_author'])
        if self.cfg['encoder']=='sasrec':
            n=x.shape[1];x=base.encoder(base.dropout(x+base.position.weight[None,:n]),mask=base.causal[:n,:n],src_key_padding_mask=b['sequence_video']==0)
        else:x,_=base.encoder(x)
        return base.norm(x[torch.arange(len(x),device=x.device),b['length']-1])
    def ranking(self,h,b,data):
        cfg=self.cfg;table=self.table(data);r=h;e=h
        if cfg['score'] in ['L','P'] and cfg['projection']:r=self.projection_R(h);e=self.projection_E(h)
        sr=r@table.T;se=e@table.T if cfg['score'] in ['L','P'] else sr
        extra=torch.zeros_like(sr)
        if cfg['bias']:extra=extra+self.base.item_bias(data.catv).T+self.base.author_bias(data.cata).T
        if cfg['candidate_features']:extra=extra+self.base.familiarity(b['features']).squeeze(-1)
        sr=sr+extra;se=se+extra if cfg['score'] in ['L','P'] else sr
        g=self.base.gate_value(dict(b,length=b['full_history_length'])) if cfg['request_gate'] else torch.zeros(len(h),device=h.device)
        seen=b['repeat'];c=b['candidates']
        if cfg['score']=='L':
            gr=torch.where((c&~seen).any(1),F.logsigmoid(g),0.);ge=torch.where(seen.any(1),F.logsigmoid(-g),0.)
            score=torch.where(seen,conditional(sr,seen)+gr[:,None],conditional(se,c&~seen)+ge[:,None])
        else:score=torch.where(seen,sr,se)+seen*g[:,None]
        return score.masked_fill(~c,-torch.inf)
    def training_history(self,b):
        # Step-keyed stream pairs encoder dropout across objectives and variants.
        with isolated(self.training_seed+70000019+100003*self.step,self.device):
            h=self.encode(b)
            if self.cfg['predictor']=='ta':
                keep=(torch.rand(len(h),1,device=h.device)>=self.opts['p']).to(h.dtype)
                h=h*keep+self.core.none_embedding.weight*(1-keep)
            return h
    def loss(self,b,data):
        h=self.training_history(b);cfg=self.cfg
        if cfg['predictor']!='ta':
            if cfg['predictor']=='mlp':h=self.mlp(h)
            return F.cross_entropy(self.ranking(h,b,data),b['target'])
        table=self.table(data);x=table[b['target']];t=torch.randint(0,self.opts['timesteps'],(len(h),),device=h.device)
        objective=cfg['objective'];value=torch.zeros((),device=h.device)
        if objective in ['ta','ta+ce']:
            if self.stage=='pretrain':value=self.diff.p_losses(self.core,x,h,t,self.opts['lambda_con'])
            else:
                neg=torch.multinomial(b['candidates'].float(),1).squeeze(1)
                value=self.diff.p_losses(self.core,self.reference,x,table[neg],h,t,loss_type='l2')
        if objective in ['ta+ce','ta_ce_only']:
            if cfg['ce_noise']:z=self.diff.q_sample(x,t,noise=torch.randn_like(x));ct=t
            else:z=torch.zeros_like(x);ct=torch.full_like(t,self.opts['timesteps'])
            pred=self.core(z,h,ct);value=value+cfg['ce_weight']*F.cross_entropy(self.ranking(pred,b,data),b['target'])
        return value
    def query_noise(self,ids,seed,stream):
        # Individual generator per request avoids batch-size/tail/restart RNG dependence.
        rows=[]
        for q in ids.detach().cpu().tolist():
            gen=torch.Generator(device=self.device);gen.manual_seed((int(seed)+1000003*int(q)+99194853094755497*stream)%2**63)
            rows.append(torch.randn(64,generator=gen,device=self.device))
        return torch.stack(rows)
    def sample(self,h,ids,sampling_seed,zero_noise=False):
        d=self.diff;T=d.timesteps;nodes=[T,0];indices=[0,T-1]
        alpha=d.alphas_cumprod[indices];prev=F.pad(alpha[:-1],(1,0),value=1.)
        c1=prev.sqrt()-(1-prev).sqrt()/(1/alpha-1).sqrt();c2=(1-prev).sqrt()/(1-alpha).sqrt()
        x=torch.zeros_like(h) if zero_noise else self.query_noise(ids,sampling_seed,0)
        for i,t in enumerate(nodes):
            step=torch.full((len(h),),t,device=h.device,dtype=torch.long);n=1-i
            clean=(1+d.w)*self.core(x,h,step)-d.w*self.core.forward_uncon(x,step)
            x=c1[n]*clean+c2[n]*x
            if n and not zero_noise:x=x+d.posterior_variance[n].sqrt()*self.query_noise(ids,sampling_seed,i+1)
        return x
    def scores(self,b,data,sampling_seed=91042,zero_noise=False):
        h=self.encode(b)
        if self.cfg['predictor']=='ta':h=self.sample(h,b['ids'],sampling_seed,zero_noise)
        elif self.cfg['predictor']=='mlp':h=self.mlp(h)
        return self.ranking(h,b,data)
    def transition(self):
        assert self.stage=='pretrain';self.stage='finetune';_,self.diff,self.opts=namespace(self.cfg,self.device,'finetune')
        if self.cfg['objective']!='ta_ce_only':self.reference=copy.deepcopy(self.core).requires_grad_(False).eval()
    def cost(self):
        active=[]
        for name,p in self.named_parameters():
            if name.startswith('reference.'):continue
            if name.startswith('mlp.') and self.cfg['predictor']!='mlp':continue
            if name.startswith('projection_') and not(self.cfg['score'] in ['L','P'] and self.cfg['projection']):continue
            if name.startswith('base.familiarity') and not self.cfg['candidate_features']:continue
            if name.startswith('base.gate') and not self.cfg['request_gate']:continue
            if name.startswith(('base.item_bias','base.author_bias')) and not self.cfg['bias']:continue
            if name.startswith(('base.out_video','base.out_author')) and (self.cfg['tied'] or self.cfg['encoder']=='tenc'):continue
            if self.cfg['encoder']=='tenc' and name.startswith(('base.video','base.author.','base.encoder','base.position','base.norm')):continue
            active.append(p.numel())
        return dict(allocated=sum(p.numel() for p in self.parameters()),serving=sum(active),trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),reference=sum(p.numel() for p in self.reference.parameters()) if self.reference is not None else 0,
          predictor=self.cfg['predictor'],encoder=self.cfg['encoder'],tied=self.cfg['tied'],score=self.cfg['score'],depth=1 if self.cfg['encoder']=='tenc' else 2,mask='pinned source Tenc' if self.cfg['encoder']=='tenc' else 'causal SASRec' if self.cfg['encoder']=='sasrec' else 'causal GRU')
