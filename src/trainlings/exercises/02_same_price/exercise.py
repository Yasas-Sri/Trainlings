import torch
import torch.nn as nn
from trainlings.data import house_prices


def train(seed, log):
    x, y = house_prices(2000, seed)
    model = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(600):
        batch = torch.randint(0, len(x), (128,))
        pred = model(x[batch])
        loss = ((pred - y[batch]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
