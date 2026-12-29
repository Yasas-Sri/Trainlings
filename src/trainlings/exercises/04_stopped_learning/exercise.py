import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import spirals


def train(seed, log):
    x, y = spirals(2000, seed)
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.3)  # drop the lr every 10 epochs

    step = 0
    for epoch in range(30):
        for batch in torch.randperm(len(x)).split(100):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            log(step, loss)
            step += 1
    return model
