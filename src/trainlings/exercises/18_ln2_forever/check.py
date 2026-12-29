import torch
from trainlings.data import true_quality


def evaluate(exercise, result, seed):
    """DPO should learn how often people prefer a over b. Compare that with the truth, for every pair."""
    policy, reference = result
    torch.manual_seed(seed)
    start = torch.nn.Embedding(8, 6).weight  # the policy before training, rebuilt from the seed
    shift = exercise.BETA * (policy.weight - start)
    said = torch.sigmoid(shift[:, :, None] - shift[:, None, :])
    q = true_quality()
    truth = torch.sigmoid(q[:, :, None] - q[:, None, :])
    return (said - truth).abs().mean()
