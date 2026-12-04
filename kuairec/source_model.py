"""Literal pinned author objectives. Source execution is AST definitions only."""
from pathlib import Path
from types import SimpleNamespace
import ast,math,random,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
def definitions(path,ns):
    source=path.read_text(encoding='utf-8-sig')
    # Execution-only device placement; preserve B1 dimension in the author's gather.
    source=source.replace('.cuda()', '.to(device)').replace('state_hidden.squeeze()', 'state_hidden.squeeze(1)')
    tree=ast.parse(source,filename=str(path));tree.body=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))]
    exec(compile(tree,str(path),'exec'),ns)
def namespace(cfg,device,stage):
    name='CARD.py' if cfg['family']=='card' else 'main.py' if stage=='pretrain' else 'finetune.py'
    opts=dict(cfg);opts.update(cfg.get(stage,{}))
    args=SimpleNamespace(**opts);ns=dict(torch=torch,nn=nn,F=F,np=np,math=math,random=random,args=args,device=torch.device(device))
    ns['extract_axis_1']=lambda x,i:x[torch.arange(len(x),device=x.device),torch.as_tensor(i,device=x.device)].unsqueeze(1)
    definitions(HERE/'upstream/Modules.py',ns);definitions(HERE/'upstream'/name,ns)
    # The original extract() moves indices to CPU on every call. Move once.
    ns['extract']=lambda a,t,shape:a.gather(0,t).reshape(t.shape[0],*((1,)*(len(shape)-1)))
    d=ns['diffusion'](opts['timesteps'],opts['beta_start'],opts['beta_end'],opts['w'],opts['linespace'])
    for key,value in vars(d).items():
        if torch.is_tensor(value):setattr(d,key,value.to(device))
    ns['diff']=d
    return ns,d,opts
class AuthorDiffusion(nn.Module):
    def __init__(self,meta,cfg,device,stage=None):
        super().__init__();self.cfg=copy.deepcopy(cfg);self.stage=stage or ('pretrain' if cfg['family']=='tarec' else 'single');self.n=meta['public_item_count'];self.device=torch.device(device)
        ns,self.diff,self.opts=namespace(cfg,device,self.stage);self.source_module=ns["Tenc"].__module__
        self.core=ns['Tenc'](64,self.n,10,cfg['dropout'],'mlp1',self.device).to(device)
        self.reference=None
        if self.stage=='finetune':
            self.reference=copy.deepcopy(self.core)
            for p in self.reference.parameters():p.requires_grad_(False)
            self.reference.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.reference is not None:self.reference.eval()
        return self
    def states(self,b):return torch.where(b['sequence_video']==0,self.n,b['sequence_video']-1)
    def initialize_finetune(self,pretrain):
        assert self.stage=='finetune'
        weights={k[len('core.'):]:v for k,v in pretrain.items() if k.startswith('core.')}
        self.core.load_state_dict(weights,strict=True);self.reference.load_state_dict(weights,strict=True)
    def loss_scalar(self,b,data):
        c=self.core;states=self.states(b);x=c.cacu_x(b['target'])
        if self.cfg['family']=='card':
            h=c.cacu_h(states,b['length'],self.opts['p'],self.opts['p1'],self.opts['p2'])
        else:
            # Literal author negative identities are uniform, including accidental positives.
            neg=torch.randint(0,self.n,(len(states),),device='cpu').to(self.device) if self.stage=='finetune' else None
            h=c.cacu_h(states,b['length'],self.opts['p'])
        t=torch.randint(0,self.opts['timesteps'],(len(states),),device=self.device).long()
        if self.cfg['family']=='card':return self.diff.p_losses(c,x,h,t,loss_type='l2')[0]
        if self.stage=='pretrain':return self.diff.p_losses(c,x,h,t,self.opts['lambda_con'])
        return self.opts.get('apa_weight',1.)*self.diff.p_losses(c,self.reference,x,c.cacu_x(neg),h,t,loss_type='l2')
    @torch.no_grad()
    def scores(self,b,data):
        # No target, candidate, user, ID or feature reads are permitted here.
        return self.core.predict(self.states(b),b['length'],self.diff)[:,:self.n]
    def inference(self,linespace,w):
        cfg=copy.deepcopy(self.cfg);cfg[self.stage]=dict(cfg.get(self.stage,{}),linespace=linespace,w=w)
        _,self.diff,self.opts=namespace(cfg,self.device,self.stage)
def create_model(meta,cfg,protocol,device):
    assert protocol=='public';return AuthorDiffusion(meta,cfg,device)
