"""Synthetic datasets. Everything is generated, so nothing is downloaded.

Rule: the data makers are always correct. If a story involves bad data handling, the bug is in exercise.py.
"""

import math

import torch
from torch import Tensor


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def spirals(n: int, seed: int, classes: int = 3) -> tuple[Tensor, Tensor]:
    """Interleaved 2-D spirals. Not linearly separable, easy for a small MLP."""
    g = _gen(seed)
    y = torch.randint(0, classes, (n,), generator=g)
    r = torch.rand(n, generator=g) * 0.95 + 0.05
    angle = r * 4.0 + y * (2 * math.pi / classes) + torch.randn(n, generator=g) * 0.08
    return torch.stack([r * angle.cos(), r * angle.sin()], 1) * 2, y


def house_prices(n: int, seed: int) -> tuple[Tensor, Tensor]:
    """Regression with a nonlinear signal and little noise. y has shape (n,)."""
    g = _gen(seed)
    x = torch.randn(n, 6, generator=g)
    y = 2 * x[:, 0] - 1.5 * x[:, 1] + x[:, 2] * x[:, 3] + torch.sin(2 * x[:, 4]) + 3
    return x, y + 0.1 * torch.randn(n, generator=g)


def many_classes(n: int, seed: int, classes: int = 100, dim: int = 32) -> tuple[Tensor, Tensor]:
    """One Gaussian blob per class. The blob centres are the same for every seed."""
    centres = torch.randn(classes, dim, generator=_gen(1234)) * 1.0
    g = _gen(seed)
    y = torch.randint(0, classes, (n,), generator=g)
    return centres[y] + 0.5 * torch.randn(n, dim, generator=g), y


def sensors(n: int, seed: int, classes: int = 4, dim: int = 16) -> tuple[Tensor, Tensor]:
    """Blobs whose features have very different scales, so normalisation matters."""
    centres = torch.randn(classes, dim, generator=_gen(77)) * 0.9
    scale = torch.logspace(-1, 1.5, dim)
    g = _gen(seed)
    y = torch.randint(0, classes, (n,), generator=g)
    return (centres[y] + 0.6 * torch.randn(n, dim, generator=g)) * scale + scale, y


def arrows(n: int, seed: int, size: int = 12) -> tuple[Tensor, Tensor]:
    """Small images of arrows. Labels: 0 left, 1 right, 2 up, 3 down."""
    g = _gen(seed)
    y = torch.randint(0, 4, (n,), generator=g)
    img = torch.zeros(n, 1, size, size)
    dy = torch.randint(0, 3, (n,), generator=g)
    dx = torch.randint(0, 3, (n,), generator=g)
    right = torch.zeros(9, 9)
    right[4, :] = 1
    for k in range(1, 4):
        right[4 - k, 8 - k] = right[4 + k, 8 - k] = 1
    shapes = [right.flip(1), right, right.rot90(1), right.rot90(3)]
    for i in range(n):
        a, b = int(dy[i]), int(dx[i])
        img[i, 0, a : a + 9, b : b + 9] = shapes[int(y[i])]
    return img + 0.3 * torch.randn(img.shape, generator=g), y


def patients(users: int, scans_per_user: int, seed: int, dim: int = 24) -> tuple[Tensor, Tensor, Tensor]:
    """Several near-identical scans per person. Returns x, y, user_id.

    A person's label is only weakly related to their features, but their scans look alike.
    """
    g = _gen(seed)
    who = torch.randn(users, dim, generator=g)
    label = ((who[:, :3].sum(1) * 0.6 + torch.randn(users, generator=g)) > 0).long()
    user = torch.arange(users).repeat_interleave(scans_per_user)
    x = who[user] + 0.15 * torch.randn(len(user), dim, generator=g)
    order = torch.randperm(len(user), generator=g)
    return x[order], label[user][order], user[order]


def who_came_first(n: int, seed: int, length: int = 12, vocab: int = 10) -> tuple[Tensor, Tensor]:
    """Token sequences with one 1 and one 2. Label 1 if the 1 comes before the 2."""
    g = _gen(seed)
    x = torch.randint(3, vocab, (n, length), generator=g)
    pos = torch.rand(n, length, generator=g).argsort(1)[:, :2]
    rows = torch.arange(n)
    x[rows, pos[:, 0]] = 1
    x[rows, pos[:, 1]] = 2
    return x, (pos[:, 0] < pos[:, 1]).long()


def repeats(n: int, seed: int, period: int = 6, times: int = 4, vocab: int = 16) -> Tensor:
    """A random pattern repeated several times. After the first copy, every token is predictable."""
    g = _gen(seed)
    return torch.randint(1, vocab, (n, period), generator=g).repeat(1, times)


def habits(n: int, seed: int, length: int = 20, vocab: int = 16, noise: float = 0.15) -> Tensor:
    """Each token has one favourite next token, followed 85% of the time. All seeds share the same habits.

    The best possible next-token accuracy is about 0.86, so a loss near zero means the model is cheating.
    """
    order = torch.randperm(vocab - 1, generator=_gen(5)) + 1
    favourite = torch.zeros(vocab, dtype=torch.long)
    favourite[order] = order.roll(-1)
    g = _gen(seed)
    x = torch.randint(1, vocab, (n, length), generator=g)
    keep = torch.rand(n, length, generator=g) > noise
    for t in range(1, length):
        x[:, t] = torch.where(keep[:, t], favourite[x[:, t - 1]], x[:, t])
    return x


def reviews(n: int, seed: int, longest: int = 10, vocab: int = 20) -> tuple[list[Tensor], Tensor]:
    """Short texts of 3 to `longest` words. Words 1-9 are good, 10-19 are bad. Label 1 if most words are good.

    Returns a list of 1-D tensors with different lengths, and the labels.
    """
    g = _gen(seed)
    lengths = (torch.randint(1, (longest - 1) // 2 + 1, (n,), generator=g) * 2 + 1).tolist()
    texts = [torch.randint(1, vocab, (k,), generator=g) for k in lengths]
    return texts, torch.tensor([int((t < 10).sum() * 2 > len(t)) for t in texts])


def preferences(n: int, seed: int, prompts: int = 8, replies: int = 6) -> tuple[Tensor, Tensor, Tensor]:
    """People compare two replies to the same prompt. Returns prompt, winner, loser.

    True chance that reply a beats b is sigmoid(quality[a] - quality[b]). See `true_quality`.
    """
    g = _gen(seed)
    quality = true_quality(prompts, replies)
    prompt = torch.randint(0, prompts, (n,), generator=g)
    a = torch.randint(0, replies, (n,), generator=g)
    b = (a + torch.randint(1, replies, (n,), generator=g)) % replies
    a_wins = torch.rand(n, generator=g) < torch.sigmoid(quality[prompt, a] - quality[prompt, b])
    return prompt, torch.where(a_wins, a, b), torch.where(a_wins, b, a)


def true_quality(prompts: int = 8, replies: int = 6) -> Tensor:
    return torch.randn(prompts, replies, generator=_gen(9)) * 1.2
