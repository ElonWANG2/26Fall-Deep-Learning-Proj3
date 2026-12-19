"""Independent recount from checkpoints, without the project's label function."""
import csv
import hashlib
from pathlib import Path
import argparse
import torch
import numpy as np
from data import SPLITS, generate
from train import jobs
from model import Transformer

@torch.inference_mode()
def verify(root):
    torch.set_num_threads(1)
    x = generate(*SPLITS['test'])
    oracle = {t:[] for t in ('previous','lookup','switch')}
    for seq in x.tolist():
        table = {a:b for a,b,_,_ in seq}
        p = [row[1] for row in seq[:-1]]
        k = [table[row[2]] for row in seq[1:]]
        oracle['previous'].append(p)
        oracle['lookup'].append(k)
        oracle['switch'].append([b if row[3] else a for a,b,row in zip(p,k,seq[1:])])
    y = {t:torch.tensor(val) for t,val in oracle.items()}
    with (root/'scores.csv').open() as f:
        scores = {(r['task'],r['variant'],int(r['seed'])):r for r in csv.DictReader(f) if r['length']=='8'}
    total = 0
    for key in jobs():
        task,v,s = key
        m = Transformer(v)
        state = torch.load(root/'weights'/f'{task}_{v}_{s}.pt',weights_only=True,map_location='cpu')
        m.load_state_dict(state,strict=True)
        m.eval()
        ok = m(x)[:,1:].argmax(2).eq(y[task])
        assert int(ok.sum())==int(scores[key]['correct']),key
        assert ok.all(1).double().mean().item()==float(scores[key]['exact']),key
        total += 1
    print(f'Independent L=8 recount passed for {total} checkpoints.')
    with (root/'probe.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==100
    assert all(np.isclose(float(r['selected_acc']),float(r['uniform_acc'])) for r in rows if r['k'] in ('0','4'))
    print('Head-subset endpoint checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--hashes',action='store_true')
    args=p.parse_args()
    if args.hashes:
        lines=Path('SHA256SUMS.txt').read_text().splitlines()
        for line in lines:
            digest,name=line.split('  ',1)
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
        print(f'Verified {len(lines)} file hashes.')
    verify(args.out)
