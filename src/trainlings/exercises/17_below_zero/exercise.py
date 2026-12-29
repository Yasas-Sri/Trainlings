import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import many_classes


def train(seed, log):
    """Distillation: a small student copies the probabilities of a teacher."""
    x, _ = many_classes(6000, seed, classes=10)
    torch.manual_seed(0)
    teacher = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 10)).requires_grad_(False)
    teacher[2].weight.mul_(4)
    torch.manual_seed(seed)

    student = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    for step in range(600):
        batch = x[torch.randint(0, len(x), (128,))]
        target = teacher(batch).softmax(-1)
        pred = student(batch).softmax(-1)
        loss = F.kl_div(pred, target, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return student, teacher
