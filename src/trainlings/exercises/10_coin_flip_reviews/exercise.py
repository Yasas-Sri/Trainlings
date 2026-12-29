import torch
import torch.nn as nn
import torch.nn.functional as F
from trainlings.data import reviews


class Classifier(nn.Module):
    def __init__(self, vocab=20, dim=32):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim, padding_idx=0)
        self.rnn = nn.GRU(dim, 32, batch_first=True)
        self.head = nn.Linear(32, 2)

    def forward(self, ids):
        """ids: (batch, length). 0 is the padding token."""
        states, _ = self.rnn(self.tok(ids))
        last = states[:, -1]  # the state after the last word has seen the whole text
        return self.head(last)


def train(seed, log):
    texts, y = reviews(4000, seed)
    x = nn.utils.rnn.pad_sequence(texts, batch_first=True)
    x = F.pad(x, (0, 64 - x.shape[1]))  # every batch has shape (batch, 64)

    model = Classifier()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(300):
        batch = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log(step, loss)
    return model
