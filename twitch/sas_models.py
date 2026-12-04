"""Matched GRU / causal self-attention families, exact active-set likelihoods.

These are controlled architecture implementations, not author-native benchmarks.
All variants receive the same full-prefix seen indicator and target-free gate
features. Compact item IDs are the union of the minibatch's exact active sets.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, family, n_items, hidden=64, window=50, layers=1, heads=4, dropout=0.):
        super().__init__()
        self.family = family
        self.embedding = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=.02)
        with torch.no_grad(): self.embedding.weight[0].zero_()
        if family == 'gru':
            self.sequence = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                                   dropout=dropout if layers > 1 else 0.)
            self.output = nn.Linear(hidden, hidden)
        elif family == 'sasrec':
            self.position = nn.Embedding(window + 1, hidden, padding_idx=0)
            nn.init.normal_(self.position.weight, std=.02)
            layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout,
                       activation='gelu', batch_first=True, norm_first=True)
            self.sequence = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.output = nn.LayerNorm(hidden)
        else: raise ValueError(family)

    def forward(self, sequence):
        sequence = sequence.long()
        lengths = (sequence > 0).sum(1)
        assert bool((lengths > 0).all()), 'Empty histories use the common popularity fallback'
        values = self.embedding(sequence)
        if self.family == 'gru':
            packed = nn.utils.rnn.pack_padded_sequence(values, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, state = self.sequence(packed)
            return self.output(state[-1])
        positions = (lengths[:, None] - torch.arange(sequence.shape[1], device=sequence.device)[None]).clamp_min(0)
        positions = positions.masked_fill(sequence == 0, 0)
        values = values + self.position(positions)
        causal = torch.triu(torch.ones(sequence.shape[1], sequence.shape[1], dtype=torch.bool, device=sequence.device), diagonal=1)
        values = self.sequence(values, mask=causal, src_key_padding_mask=sequence == 0)
        return self.output(values[torch.arange(len(sequence), device=sequence.device), lengths - 1])


class Head(nn.Module):
    def __init__(self, n_items, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_items + 1, hidden))
        nn.init.normal_(self.weight, std=.02)

    def forward(self, representation, items):
        # Matrix multiplication avoids an examples x catalogue x hidden tensor.
        return representation @ self.weight.index_select(0, items.long()).T


def conditional(logits, support):
    """Zero-probability empty branches with finite backward intermediates."""
    present = support.any(1)
    safe = support.clone()
    safe[~present, 0] = True
    logp = F.log_softmax(logits.masked_fill(~safe, -torch.inf), dim=1)
    return logp.masked_fill(~support, -torch.inf)


class ArmModel(nn.Module):
    def __init__(self, family, variant, n_items, hidden=64, window=50, layers=1, heads=4, dropout=0.):
        super().__init__()
        assert variant in ('unified', 'shared', 'independent')
        self.variant = variant
        self.encoder = Encoder(family, n_items, hidden, window, layers, heads, dropout)
        self.head = Head(n_items, hidden)
        self.gate = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 1))
        if variant != 'unified': self.explore_head = copy.deepcopy(self.head)
        if variant == 'independent': self.explore_encoder = copy.deepcopy(self.encoder)

    def log_prob(self, sequence, items, active, seen, features):
        assert bool(active.any(1).all())
        h = self.encoder(sequence)
        score = self.head(h, items)
        gate = self.gate(features).squeeze(1)
        if self.variant == 'unified':
            # Gives A the same full-prefix seen information available to C/D.
            return F.log_softmax((score + seen * gate[:, None]).masked_fill(~active, -torch.inf), dim=1)
        other = self.explore_encoder(sequence) if self.variant == 'independent' else h
        exp_score = self.explore_head(other, items)
        repeat_support, explore_support = active & seen, active & ~seen
        has_r, has_e = repeat_support.any(1), explore_support.any(1)
        log_r = torch.where(has_e, F.logsigmoid(gate), torch.zeros_like(gate))
        log_e = torch.where(has_r, F.logsigmoid(-gate), torch.zeros_like(gate))
        r = conditional(score, repeat_support) + log_r[:, None]
        e = conditional(exp_score, explore_support) + log_e[:, None]
        return torch.where(seen, r, e)

    def loss(self, sequence, items, active, seen, features, targets):
        logp = self.log_prob(sequence, items, active, seen, features)
        return -logp.gather(1, targets.long()[:, None]).mean()

    def clip(self, norm):
        if self.variant == 'independent':
            # No cross-arm clipping scale: each expert's parameters remain local.
            groups = [list(self.encoder.parameters()) + list(self.head.parameters()),
                      list(self.explore_encoder.parameters()) + list(self.explore_head.parameters()),
                      list(self.gate.parameters())]
            return torch.stack([torch.nn.utils.clip_grad_norm_(group, norm) for group in groups]).max()
        return torch.nn.utils.clip_grad_norm_(self.parameters(), norm)


class Ensemble(nn.Module):
    """Independent all-event losses; equal probability average at inference."""
    def __init__(self, family, n_items, config, seed):
        super().__init__()
        members = []
        for component in range(2):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) + 100003 * component)
                members.append(ArmModel(family, 'unified', n_items, **config))
        self.members = nn.ModuleList(members)

    def log_prob(self, *args):
        a, b = [model.log_prob(*args) for model in self.members]
        return torch.logaddexp(a, b) - math.log(2.)

    def loss(self, *args):
        # Each member receives its ordinary per-example gradient, not half of it.
        return sum(model.loss(*args) for model in self.members)

    def clip(self, norm):
        return torch.stack([torch.nn.utils.clip_grad_norm_(m.parameters(), norm) for m in self.members]).max()


class IndependentExpert(nn.Module):
    """Reusable expert. Loss uses the original all-event batch denominator."""
    def __init__(self, family, n_items, config, group):
        super().__init__()
        assert group in ('return', 'explore')
        self.group = group
        kwargs = {k: config[k] for k in ('hidden', 'window', 'layers', 'heads', 'dropout') if k in config}
        self.encoder = Encoder(family, n_items, **kwargs)
        self.head = Head(n_items, config.get('hidden', 64))

    def log_prob(self, sequence, items, active, seen):
        support = active & (seen if self.group == 'return' else ~seen)
        return conditional(self.head(self.encoder(sequence), items), support)

    def loss(self, sequence, items, active, seen, targets):
        logp = self.log_prob(sequence, items, active, seen)
        target_group = seen.gather(1, targets.long()[:, None]).squeeze(1)
        selected = target_group if self.group == 'return' else ~target_group
        target_logp = logp.gather(1, targets.long()[:, None]).squeeze(1)
        return torch.where(selected, -target_logp, torch.zeros_like(target_logp)).mean()


def expert_state(model, group):
    assert model.variant == 'independent'
    encoder = model.encoder if group == 'return' else model.explore_encoder
    head = model.head if group == 'return' else model.explore_head
    return {**{'encoder.' + k: v for k, v in encoder.state_dict().items()},
            **{'head.' + k: v for k, v in head.state_dict().items()}}


def make(family, variant, n_items, config, seed):
    keys = ('hidden', 'window', 'layers', 'heads', 'dropout')
    kwargs = {k: config[k] for k in keys if k in config}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        if variant == 'ensemble': return Ensemble(family, n_items, kwargs, seed)
        return ArmModel(family, variant, n_items, **kwargs)
