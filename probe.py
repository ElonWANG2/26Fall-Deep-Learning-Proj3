"""Exploratory: rank the first layer's heads by validation alignment only.
Compare zeroing top k to the exact uniform-subset average at the same k.
"""
from itertools import combinations
from pathlib import Path
import csv
import argparse
import torch
from data import split
from evaluate import branches, mean
from model import Transformer
from train import SEEDS

@torch.inference_mode()
def probe(root):
    torch.set_num_threads(1)
    vx,_,_ = split('val','switch')
    x,y,_ = split('test','switch')
    val_groups, groups = branches(vx), branches(x)
    rows = []
    for v in ('base','relative'):
        for seed in SEEDS:
            net = Transformer(v)
            net.load_state_dict(torch.load(root/'weights'/f'switch_{v}_{seed}.pt',
                                           weights_only=True,map_location='cpu'))
            net.eval()
            a = net(vx,trace=True)[1][0][:,:,1:]
            subsets = [ids for k in range(5) for ids in combinations(range(4),k)]
            matches = {ids:net(x,mute=(0,list(ids)))[:,1:].argmax(-1).eq(y) for ids in subsets}
            for name,(vm,vi,_),(mask,_,_) in zip(('previous','lookup'),val_groups,groups):
                mass = a.gather(3,vi[:,None,:,None].expand(-1,4,-1,1)).squeeze(-1)
                rank = mass.transpose(1,2)[vm].mean(0).argsort(descending=True).tolist()
                acc = {ids:mean(ok[mask]) for ids,ok in matches.items()}
                for k in range(5):
                    top = tuple(sorted(rank[:k]))
                    all_k = [score for ids,score in acc.items() if len(ids)==k]
                    rows.append(dict(variant=v,seed=seed,branch=name,k=k,
                        validation_order='>'.join(str(j+1) for j in rank),
                        selected_acc=acc[top],uniform_acc=sum(all_k)/len(all_k),
                        selected_drop=acc[()]-acc[top],subsets=len(all_k)))
    with (root/'probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs'))
    probe(p.parse_args().out)
