import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import spirals
from torch.utils.data import DataLoader, TensorDataset


def train(seed, log):
    x, y = spirals(9000, seed)
    order = y.argsort()  # the files on disk are stored one folder per class
    loader = DataLoader(TensorDataset(x[order], y[order]), batch_size=50)

    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    step = 0
    for epoch in range(5):
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            log(step, loss)
            step += 1
    return model
