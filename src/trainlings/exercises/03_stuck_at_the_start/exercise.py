import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import many_classes


class Classifier(nn.Module):
    def __init__(self, dim=32, classes=100):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, 128), nn.ReLU())
        self.head = nn.Linear(128, classes)

    def forward(self, x):
        return self.head(self.body(x)).softmax(dim=-1)


def train(seed, log):
    x, y = many_classes(8000, seed)
    model = Classifier()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    for step in range(250):
        batch = torch.randint(0, len(x), (128,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
