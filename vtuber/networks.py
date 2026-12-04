import torch
from torch import nn
from models import Encoder, Head, conditional

class Network(nn.Module):
    def __init__(self, family, data):
        super().__init__()
        assert family == 'sasrec'
        self.encoder = Encoder('sasrec',data.n_items,64,data.window,1,4,0.)
        self.head = Head(data.n_items,64)

    def scores(self, batch):
        h = self.encoder(batch['sequence'])
        ids = batch['items']
        return h @ self.head.weight[ids].T

    def loss(self, batch, mode):
        assert mode == 'unified'
        logp = conditional(self.scores(batch), batch['active'])
        return -logp.gather(1, batch['target_index'][:,None]).mean()
