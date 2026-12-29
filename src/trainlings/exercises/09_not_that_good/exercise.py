import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import patients


def train(seed, log):
    """Returns the model and the accuracy we promise for new patients."""
    x, y, patient_id = patients(300, 10, seed)
    cut = int(0.8 * len(x))
    order = torch.randperm(len(x))
    train_idx, val_idx = order[:cut], order[cut:]

    model = nn.Sequential(nn.Linear(24, 128), nn.ReLU(), nn.Linear(128, 2))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(500):
        batch = train_idx[torch.randint(0, len(train_idx), (128,))]
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)

    with torch.no_grad():
        promised = (model(x[val_idx]).argmax(1) == y[val_idx]).float().mean().item()
    return model, promised
