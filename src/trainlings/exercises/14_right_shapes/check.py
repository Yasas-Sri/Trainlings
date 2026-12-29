import torch
from trainlings.data import repeats


def evaluate(exercise, result, seed):
    """Real use: the model only gets the past. The pattern has 6 tokens, so from token 6 on it is predictable."""
    model, ids = result.eval(), repeats(300, seed + 10_000)
    cuts = range(7, 23)
    right = [(model(ids[:, :t])[:, -1].argmax(-1) == ids[:, t]).float().mean() for t in cuts]
    return torch.stack(right).mean()
