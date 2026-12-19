"""Train final-step checkpoints only. This module never evaluates a test split."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from data import BATCH, STEPS, TASKS, split
from model import Transformer, VARIANTS, FOLLOWUP, VOCAB

SEEDS = (11, 23, 37, 53, 71)
INTERVAL = 20


@lru_cache(maxsize=3)
def datasets(task):
    return split('train',task)[:2], split('val',task)[:2]


def train(job):
    task, variant, seed, root = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = Transformer(variant)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    (x,y),(vx,vy) = datasets(task)
    order = torch.randperm(len(x),generator=torch.Generator().manual_seed(seed+5000))
    n_params = sum(p.numel() for p in model.parameters())
    rows, losses, norms = [], [], []
    start = time.perf_counter()
    for step in range(STEPS+1):
        if step:
            ix = order[(step-1)*BATCH:step*BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(x[ix])[:,1:]
            loss = F.cross_entropy(logits.reshape(-1,VOCAB),y[ix].flatten())
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            norms.append(grad.item())
        if step % INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                pred = model(vx)[:,1:]
                ce = F.cross_entropy(pred.reshape(-1,VOCAB),vy.flatten()).item()
                ok = pred.argmax(-1).eq(vy)
            rows.append(dict(task=task,variant=variant,seed=seed,parameters=n_params,
                             step=step,train_ce=sum(losses)/len(losses) if losses else '',
                             grad_max=max(norms) if norms else '',val_ce=ce,
                             val_acc=ok.double().mean().item(),val_exact=ok.all(1).double().mean().item(),
                             elapsed=time.perf_counter()-start))
            losses.clear()
            norms.clear()
            model.train()
    stem = f'{task}_{variant}_{seed}'
    with (root/'logs'/f'{stem}.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    torch.save(model.state_dict(),root/'weights'/f'{stem}.pt')
    return f"{stem}  val={rows[-1]['val_acc']:.4f}  {rows[-1]['elapsed']:.1f}s"


def jobs():
    for seed in SEEDS:
        for variant in VARIANTS + FOLLOWUP:
            for task in TASKS:
                yield task,variant,seed


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--variant',choices=VARIANTS + FOLLOWUP)
    p.add_argument('--followup-only',action='store_true')
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    for folder in ('weights','logs'):
        (args.out/folder).mkdir(parents=True,exist_ok=True)
    selected = [(t,v,s,args.out) for t,v,s in jobs()
                if (not args.followup_only or v in FOLLOWUP)
                and args.task in (None,t) and args.variant in (None,v) and args.seed in (None,s)
                and not (args.resume and (args.out/'weights'/f'{t}_{v}_{s}.pt').is_file())]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,msg in enumerate(pool.map(train,selected),1):
            print(f'{i}/{len(selected)}',msg,flush=True)
