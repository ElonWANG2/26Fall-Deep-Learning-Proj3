"""Paired examples. Columns: key, value, query, switch. Position zero is unscored."""
import numpy as np
import torch
from model import LENGTH, VOCAB

TASKS = ('previous','lookup','switch')
BATCH, STEPS = 64, 800
SPLITS = {'train':(1001, BATCH*STEPS, LENGTH), 'val':(2001, 512, LENGTH),
          'test':(3001,2048,LENGTH), 'long12':(3002,2048,12), 'long16':(3003,2048,16)}


def generate(seed, n, length):
    rng = np.random.default_rng(seed)
    def shuffled(size):
        return rng.random((n,size)).argsort(1)[:,:length]
    keys, values = shuffled(VOCAB), shuffled(VOCAB)
    queries = np.take_along_axis(keys, shuffled(length), axis=1)
    switch = rng.integers(0, 2, size=(n,length))
    return torch.from_numpy(np.stack((keys,values,queries,switch),-1)).long()


def labels(x, task):
    assert task in TASKS
    key, value, query, flag = x.unbind(-1)
    prev = torch.arange(x.size(1)-1, device=x.device).expand(x.size(0),-1)
    lookup = (query[:,1:,None] == key[:,None,:]).long().argmax(-1)
    if task == 'previous':
        src = prev
    elif task == 'lookup':
        src = lookup
    else:
        src = torch.where(flag[:,1:].bool(),lookup,prev)
    return value.gather(1,src), src


def split(name, task):
    x = generate(*SPLITS[name])
    y, src = labels(x,task)
    return x,y,src
