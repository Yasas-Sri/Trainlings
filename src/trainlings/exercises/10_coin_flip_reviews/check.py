import torch.nn as nn
from trainlings.data import reviews


def evaluate(exercise, result, seed):
    texts, y = reviews(2000, seed + 10_000)
    x = nn.functional.pad(nn.utils.rnn.pad_sequence(texts, batch_first=True), (0, 64 - max(map(len, texts))))
    return (result.eval()(x).argmax(1) == y).float().mean()
