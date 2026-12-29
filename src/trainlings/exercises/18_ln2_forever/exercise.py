import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import preferences

BETA = 0.5


def logp(model, prompt, reply):
    return model(prompt).log_softmax(-1).gather(1, reply[:, None]).squeeze(1)


def train(seed, log):
    """DPO: learn from pairs of (winner, loser), without moving too far from the reference model."""
    prompt, win, lose = preferences(6000, seed)
    policy = nn.Embedding(8, 6)  # one row of reply scores per prompt
    reference = policy
    opt = torch.optim.Adam(policy.parameters(), lr=0.03)

    for step in range(600):
        b = torch.randint(0, len(prompt), (256,))
        with torch.no_grad():
            ref_gap = logp(reference, prompt[b], win[b]) - logp(reference, prompt[b], lose[b])
        gap = logp(policy, prompt[b], win[b]) - logp(policy, prompt[b], lose[b])
        loss = -F.logsigmoid(BETA * (gap - ref_gap)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return policy, reference
