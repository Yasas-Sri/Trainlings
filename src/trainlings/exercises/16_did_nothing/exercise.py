import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import spirals


class LoRA(nn.Module):
    """Frozen linear layer plus a small trainable update: W x + B A x."""

    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T


def fit(model, x, y, steps, log=None):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    for step in range(steps):
        batch = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log:
            log(step, loss)


def train(seed, log):
    x, y = spirals(2000, seed)
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    fit(model, x, y, 400)  # this is the pretrained base model, and it works

    for i in (0, 2, 4):  # now fine-tune with LoRA: the customer uses different label numbers
        model[i] = LoRA(model[i])
    fit(model, x, (y + 1) % 3, 400, log)
    return model
