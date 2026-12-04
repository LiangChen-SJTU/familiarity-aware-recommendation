"""Author-aware controlled FM/GRU/SASRec models and transferable arm heads."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


def conditional(score, mask):
    present = mask.any(1)
    safe = mask.clone()
    safe[~present, 0] = True
    return F.log_softmax(score.masked_fill(~safe, -torch.inf), 1).masked_fill(~mask, -torch.inf)


class Model(nn.Module):
    def __init__(self, meta, backbone, head='U'):
        super().__init__()
        self.backbone, self.head = backbone, head
        nv, na = meta['input_video_vocabulary'], meta['input_author_vocabulary']
        if backbone != 'fm':
            self.video = nn.Embedding(nv, 64, padding_idx=0)
            self.author = nn.Embedding(na, 64, padding_idx=0)
        self.out_video = nn.Embedding(nv, 64, padding_idx=0)
        self.out_author = nn.Embedding(na, 64, padding_idx=0)
        self.item_bias = nn.Embedding(nv, 1)
        self.author_bias = nn.Embedding(na, 1)
        self.familiarity = nn.Linear(3, 1, bias=False)
        self.gate = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1))
        if backbone == 'fm':
            self.user = nn.Embedding(meta['users'], 64)
        elif backbone == 'gru':
            self.encoder = nn.GRU(64, 64, num_layers=2, dropout=.2, batch_first=True)
            self.norm = nn.LayerNorm(64)
        elif backbone == 'sasrec':
            self.position = nn.Embedding(50, 64)
            layer = nn.TransformerEncoderLayer(64, 2, 256, .2, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(64)
            self.dropout = nn.Dropout(.2)
        else:
            raise ValueError(backbone)
        self.register_buffer('causal', torch.triu(torch.ones(50, 50, dtype=torch.bool), 1), persistent=False)
        for p in self.parameters():
            if p.ndim > 1: nn.init.xavier_uniform_(p)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Embedding) and m.padding_idx == 0: m.weight[0].zero_()
        if head == 'S':
            self.explore_video = copy.deepcopy(self.out_video)
            self.explore_author = copy.deepcopy(self.out_author)
            self.explore_bias = copy.deepcopy(self.item_bias)
            self.explore_author_bias = copy.deepcopy(self.author_bias)
            self.explore_familiarity = copy.deepcopy(self.familiarity)
        elif head == 'L':
            self.projection_R = nn.Linear(64, 64, bias=False)
            self.projection_E = nn.Linear(64, 64, bias=False)
            with torch.no_grad():
                self.projection_R.weight.copy_(torch.eye(64))
                self.projection_E.weight.copy_(torch.eye(64))

    def encode(self, b):
        if self.backbone == 'fm': return self.user(b['user'])
        x = self.video(b['sequence_video']) + self.author(b['sequence_author'])
        if self.backbone == 'sasrec':
            x = self.dropout(x + self.position.weight[None])
            x = self.encoder(x, mask=self.causal, src_key_padding_mask=b['sequence_video'] == 0)
        else:
            # Right padding cannot affect any earlier recurrent output.
            x, _ = self.encoder(x)
        return self.norm(x[torch.arange(len(x), device=x.device), b['length'] - 1])

    def gate_value(self, b):
        c, r = b['candidates'], b['repeat']
        nr, ne = r.sum(1).float(), (c & ~r).sum(1).float()
        f = b['features']
        summary = torch.stack([torch.log1p(b['length'].float()), torch.log1p(nr), torch.log1p(ne),
                               nr / (nr + ne).clamp_min(1),
                               (f[:, :, 1] * c).sum(1) / c.sum(1).clamp_min(1),
                               (f[:, :, 2] * c).amax(1)], 1)
        return self.gate(summary).squeeze(1)

    def raw(self, h, b, data, arm='R'):
        other = self.head == 'S' and arm == 'E'
        v = (self.explore_video if other else self.out_video)(data.catv)
        a = (self.explore_author if other else self.out_author)(data.cata)
        bias = (self.explore_bias if other else self.item_bias)(data.catv).squeeze(1)
        bias = bias + (self.explore_author_bias if other else self.author_bias)(data.cata).squeeze(1)
        fam = self.explore_familiarity if other else self.familiarity
        if self.head == 'L': h = (self.projection_E if arm == 'E' else self.projection_R)(h)
        score = h @ (v + a).T + bias + fam(b['features']).squeeze(-1)
        # Three-field FM: user-video + user-author + video-author interactions.
        if self.backbone == 'fm': score = score + (v * a).sum(1)[None]
        return score

    def parts(self, b, data):
        h = self.encode(b)
        r = self.raw(h, b, data, 'R')
        e = self.raw(h, b, data, 'E') if self.head in ['S', 'L'] else r
        return r, e, self.gate_value(b)

    def forward(self, b, data):
        r, e, g = self.parts(b, data)
        c, seen = b['candidates'], b['repeat']
        if self.head == 'U': return (r + seen * g[:, None]).masked_fill(~c, -torch.inf)
        has_r, has_e = seen.any(1), (c & ~seen).any(1)
        gr = torch.where(has_e, F.logsigmoid(g), 0.)
        ge = torch.where(has_r, F.logsigmoid(-g), 0.)
        return torch.where(seen, conditional(r, seen) + gr[:, None],
                           conditional(e, c & ~seen) + ge[:, None]).masked_fill(~c, -torch.inf)


def loss(model, b, data, arm='U'):
    mask = b['candidates'] if arm == 'U' else b['repeat'] if arm == 'R' else b['candidates'] & ~b['repeat']
    assert bool(mask.gather(1, b['target'][:, None]).all())
    if arm == 'U': score = model(b, data)
    else:
        # Independent experts train only their own cohort; no unused gate gradients.
        score = model.raw(model.encode(b), b, data)
    if arm == 'U' and model.head in ['S','L']:
        return -score.gather(1,b['target'][:,None]).sum()
    return F.cross_entropy(score.masked_fill(~mask, -torch.inf), b['target'], reduction='sum')
