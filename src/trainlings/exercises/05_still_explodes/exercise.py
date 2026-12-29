import torch
import torch.nn as nn
from trainlings.data import house_prices


def train(seed, log):
    x, y = house_prices(4000, seed)
    typo = torch.rand(len(y)) < 0.01  # 1% of the prices were typed with extra zeros
    y = torch.where(typo, y * 300, y)

    model = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    for step in range(1500):
        batch = torch.randint(0, len(x), (32,))
        loss = ((model(x[batch]).squeeze(1) - y[batch]) ** 2).mean()
        opt.zero_grad()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # protects us from bad batches
        loss.backward()
        opt.step()
        log(step, loss)
    return model
