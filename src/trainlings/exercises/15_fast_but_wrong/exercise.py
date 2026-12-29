import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import repeats


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, h, past=None):
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        # With a cache we send one token at a time, and it may look at everything before it.
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        return self.out(mixed.transpose(1, 2).reshape(B, T, D)), (k, v)


class TinyLM(nn.Module):
    def __init__(self, vocab=16, dim=64, length=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(length, dim)
        self.attn = nn.ModuleList(Attention(dim, 4) for _ in range(2))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim)) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(5))
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids, cache=None):
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        new_cache = []
        for i in range(2):
            mixed, kv = self.attn[i](self.norm[2 * i](h), cache[i] if cache else None)
            h = h + mixed
            h = h + self.mlp[i](self.norm[2 * i + 1](h))
            new_cache.append(kv)
        return self.head(self.norm[4](h)), new_cache


@torch.no_grad()
def generate(model, ids, new_tokens):
    """Greedy decoding. The cache keeps old keys and values, so each step only processes one token."""
    logits, cache = model(ids)
    for _ in range(new_tokens):
        token = logits[:, -1:].argmax(-1)
        ids = torch.cat([ids, token], dim=1)
        logits, cache = model(token, cache)
    return ids


def train(seed, log):
    x = repeats(8000, seed)
    model = TinyLM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(250):
        ids = x[torch.randint(0, len(x), (64,))]
        logits, _ = model(ids)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
