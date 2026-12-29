import torch
from trainlings.data import habits


def evaluate(exercise, result, seed):
    """Real use: the model only gets the past. The best possible score is about 0.86."""
    model, ids = result.eval(), habits(400, seed + 10_000)
    right = [(model(ids[:, :t])[:, -1].argmax(-1) == ids[:, t]).float().mean() for t in range(1, 20)]
    return torch.stack(right).mean()
