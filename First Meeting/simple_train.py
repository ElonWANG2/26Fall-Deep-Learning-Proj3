import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB, LENGTH, WIDTH, HEADS = 16, 8, 48, 4
BATCH, STEPS, SEED = 64, 800, 11


def make_data(seed, n, length):
    rng = np.random.default_rng(seed)
    def shuffled(size):
        return rng.random((n, size)).argsort(1)[:, :length]
    keys, values = shuffled(VOCAB), shuffled(VOCAB)
    queries = np.take_along_axis(keys, shuffled(length), axis=1)
    switch = rng.integers(0, 2, size=(n, length))
    x = torch.from_numpy(np.stack((keys, values, queries, switch), -1)).long()

    key, value, query, flag = x.unbind(-1)
    previous = value[:, :-1]
    row = (query[:, 1:, None] == key[:, None, :]).long().argmax(-1)
    lookup = value.gather(1, row)
    return x, torch.where(flag[:, 1:].bool(), lookup, previous)


class Block(nn.Module):
    def __init__(self, relative):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.bias = nn.Parameter(torch.zeros(HEADS, 2 * LENGTH - 1)) if relative else None

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        score = q @ k.transpose(-2, -1) / math.sqrt(d // HEADS)
        if self.bias is not None:
            i = torch.arange(t)
            distance = (i[None, :] - i[:, None]).clamp(1 - LENGTH, LENGTH - 1) + LENGTH - 1
            score = score + 5 * self.bias[:, distance]
        z = score.softmax(-1) @ v
        x = x + self.out(z.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, relative):
        super().__init__()
        sizes = [(VOCAB, 12), (VOCAB, 16), (VOCAB, 12), (2, 8)]
        self.emb = nn.ModuleList(nn.Embedding(n, d) for n, d in sizes)
        self.pos = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.6)
        if relative:
            self.pos = None
        self.blocks = nn.ModuleList(Block(relative) for _ in range(2))
        self.final = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, VOCAB)

    def forward(self, tokens):
        x = torch.cat([emb(tokens[:, :, i]) for i, emb in enumerate(self.emb)], -1)
        if self.pos is not None:
            x = x + F.interpolate(self.pos.T[None], size=x.shape[1], mode='linear', align_corners=True)[0].T
        for block in self.blocks:
            x = block(x)
        return self.readout(self.final(x))


def train(relative):
    torch.manual_seed(SEED)
    model = Transformer(relative)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    x, y = make_data(1001, BATCH * STEPS, LENGTH)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED + 5000))
    for step, batch in enumerate(order.split(BATCH), 1):
        loss = F.cross_entropy(model(x[batch])[:, 1:].reshape(-1, VOCAB), y[batch].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 200 == 0:
            print(f'  step {step}  loss {loss.item():.4f}')
    return model


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name, relative in [('absolute', False), ('relative', True)]:
        print(name)
        model = train(relative)
        for seed, length in [(3001, 8), (3003, 16)]:
            x, y = make_data(seed, 2048, length)
            with torch.no_grad():
                acc = (model(x)[:, 1:].argmax(-1) == y).double().mean().item()
            print(f'  length {length}: accuracy {acc:.2%}')
