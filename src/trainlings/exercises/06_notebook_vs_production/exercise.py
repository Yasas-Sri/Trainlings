import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import sensors


def train(seed, log):
    x, y = sensors(4000, seed)
    model = nn.Sequential(
        nn.BatchNorm1d(16), nn.Linear(16, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4)
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(400):
        batch = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model


@torch.no_grad()
def predict(model, x):
    """Called by the web server. x holds the readings from one customer."""
    return model(x).argmax(1)
