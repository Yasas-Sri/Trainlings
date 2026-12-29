import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import spirals


def train(seed, log):
    x, y = spirals(1500, seed)
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    for step in range(600):
        batch = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        loss.backward()
        opt.step()
        log(step, loss)
    return model
