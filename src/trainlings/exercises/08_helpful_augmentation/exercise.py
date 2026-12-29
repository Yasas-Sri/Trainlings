import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import arrows


def augment(img):
    """Standard augmentation: random noise, random horizontal flip."""
    img = img + 0.1 * torch.randn_like(img)
    flip = torch.rand(len(img)) < 0.5
    img[flip] = img[flip].flip(-1)
    return img


def train(seed, log):
    x, y = arrows(1500, seed)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 9, 4),
    )  # fmt: skip
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(250):
        batch = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(augment(x[batch])), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
