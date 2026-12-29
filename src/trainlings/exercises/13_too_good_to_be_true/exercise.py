import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import habits


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D // self.heads)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=2)
        scores = scores.masked_fill(future, float("-inf"))
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))


class TinyLM(nn.Module):
    def __init__(self, vocab=16, dim=64, length=20):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(length, dim)
        self.attn = nn.ModuleList(Attention(dim, 4) for _ in range(2))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim)) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(5))
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for i in range(2):
            h = h + self.attn[i](self.norm[2 * i](h))
            h = h + self.mlp[i](self.norm[2 * i + 1](h))
        return self.head(self.norm[4](h))


def train(seed, log):
    x = habits(8000, seed)
    model = TinyLM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(300):
        ids = x[torch.randint(0, len(x), (64,))]
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
