import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import who_came_first


class TinyTransformer(nn.Module):
    def __init__(self, vocab=10, dim=48, length=12):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(length, dim)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(2)
        )
        self.head = nn.Linear(dim, 2)

    def forward(self, ids):
        h = self.tok(ids)
        h + self.pos(torch.arange(ids.shape[1]))
        for block in self.blocks:
            h = block(h)
        return self.head(h.mean(dim=1))


def train(seed, log):
    x, y = who_came_first(4000, seed)
    model = TinyTransformer()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    for step in range(200):
        batch = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
