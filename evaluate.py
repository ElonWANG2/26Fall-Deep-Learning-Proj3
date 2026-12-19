"""Evaluate frozen checkpoints, including rule conflicts and single-head interventions."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from data import labels, split
from model import Transformer, VOCAB, LENGTH
from train import jobs

@lru_cache(maxsize=12)
def testset(name,task):
    return split(name,task)


def mean(x):
    return x.double().mean().item()


def branches(x):
    p, pi = labels(x, 'previous')
    k, ki = labels(x, 'lookup')
    disagree = p != k
    flag = x[:,1:,3].bool()
    return [(disagree & ~flag, pi, k), (disagree & flag, ki, p)]


@torch.inference_mode()
def evaluate(job):
    task,v,s,root = job
    torch.set_num_threads(1)
    net = Transformer(v)
    net.load_state_dict(torch.load(root/'weights'/f'{task}_{v}_{s}.pt',
                                   map_location='cpu',weights_only=True))
    net.eval()
    out = {file:[] for file in ('scores','positions','switch','heads','examples','bias')}
    run = dict(task=task,variant=v,seed=s)
    for l,block in enumerate(net.blocks):
        if block.bias is not None:
            for h,row in enumerate(block.bias*block.scale):
                for j,val in enumerate(row):
                    out['bias'].append(dict(**run,layer=l+1,head=h+1,offset=j-LENGTH+1,bias=val.item()))
    for name in ('test','long12','long16'):
        x,y,src = testset(name,task)
        n,t,_ = x.shape
        meta = dict(**run,length=t)
        logits,att,states = net(x,trace=True)
        logits = logits[:,1:]
        guess = logits.argmax(-1)
        ok = guess==y
        rec = dict(**meta,n_seq=n,n_tokens=y.numel(),correct=ok.sum().item(),
                   acc=mean(ok),exact=mean(ok.all(1)),
                   ce=F.cross_entropy(logits.reshape(-1,VOCAB),y.flatten()).item())
        for layer,state in enumerate(states,1):
            unit = F.normalize(state,dim=-1)
            rec[f'cos{layer}'] = mean((unit.sum(1).square().sum(-1)-t)/(t*(t-1)))
        rec['tile_acc'] = ''
        if t > LENGTH and v == 'base':
            # Alternative position table extension, no training.
            orig = net.pos
            net.pos = torch.nn.Parameter(orig[torch.arange(t)%LENGTH],requires_grad=False)
            tiled = net(x)[:,1:].argmax(-1)
            net.pos = orig
            rec['tile_acc'] = mean(tiled==y)
        out['scores'].append(rec)
        for pos in range(1,t):
            out['positions'].append(dict(**meta,position=pos,acc=mean(ok[:,pos-1])))
        if s == 11 and v in ('base','relative','no_pos','no_skip'):
            errors = (~ok).any(1).nonzero().flatten().tolist()[:2]
            for i in sorted(set([0]+errors)):
                for j in range(t):
                    key,val,q,flag = x[i,j].tolist()
                    out['examples'].append(dict(**meta,example=i,position=j,key=key,value=val,query=q,
                        switch=flag,source=int(src[i,j-1]) if j else '',target=int(y[i,j-1]) if j else '',
                        prediction=int(guess[i,j-1]) if j else '',correct=int(ok[i,j-1]) if j else ''))
        if task != 'switch':
            continue
        flip = x.clone()
        flip[:,:,3] = 1-flip[:,:,3]
        flipped = net(flip)[:,1:].argmax(-1)
        alt_y,_ = labels(flip,'switch')
        groups = branches(x)
        for branch,(mask,ix,other) in zip(('previous','lookup'),groups):
            out['switch'].append(dict(**meta,branch=branch,count=int(mask.sum()),
                    acc=mean(ok[mask]),wrong_rule=mean((guess==other)[mask]),
                    change=mean((guess!=flipped)[mask]),both=mean((ok & (flipped==alt_y))[mask])))
        if name=='test' and v in ('base','relative'):
            for layer,a in enumerate(att):
                for head in range(a.size(1)):
                    muted = net(x,mute=(layer,head))[:,1:].argmax(-1)
                    w = a[:,head,1:]
                    for branch,(mask,ix,_) in zip(('previous','lookup'),groups):
                        acc = mean(ok[mask])
                        muted_acc = mean((muted==y)[mask])
                        out['heads'].append(dict(**meta,layer=layer+1,head=head+1,branch=branch,
                              mass=mean(w.gather(2,ix.unsqueeze(-1)).squeeze(-1)[mask]),
                              top1=mean((w.argmax(2)==ix)[mask]),acc=acc,muted=muted_acc,drop=acc-muted_acc))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--workers',type=int,default=1)
    args = p.parse_args()
    result = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for tables in pool.map(evaluate,[(*j,args.out) for j in jobs()]):
            for file,rows in tables.items():
                result.setdefault(file,[]).extend(rows)
    for file,rows in result.items():
        with (args.out/f'{file}.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        print(file,len(rows))
