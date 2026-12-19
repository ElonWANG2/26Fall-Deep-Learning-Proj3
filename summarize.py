"""Audit the result matrix and compare each variant to its paired baseline."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from train import jobs, INTERVAL, SEEDS
from data import STEPS

def summarize(root):
    keys = ['task','variant','seed']
    expected = list(jobs())
    curves = []
    budget = []
    for t,v,s in expected:
        d = pd.read_csv(root/'logs'/f'{t}_{v}_{s}.csv')
        assert d[keys].drop_duplicates().values.tolist()==[[t,v,s]]
        assert d.step.tolist()==list(range(0,STEPS+1,INTERVAL))
        assert np.isfinite(d[['train_ce','val_ce','grad_max','val_acc']].values[1:]).all()
        curves.append(d)
        early = d[d.step<=200]
        budget.append([t,v,s,d.parameters.iloc[-1],d.step[d.val_acc>=.95].min(),
                       np.trapz(early.val_acc,early.step)/200,d.val_acc.iloc[-1],d.grad_max.max()])
    pd.concat(curves).to_csv(root/'curves.csv',index=False)
    speed = pd.DataFrame(budget,columns=keys+['parameters','reach95','auc200','final_val','peak_grad'])
    scores = pd.read_csv(root/'scores.csv')
    assert not scores.duplicated(keys+['length']).any()
    assert np.allclose(scores.correct/scores.n_tokens,scores.acc)
    assert ((scores.exact<=scores.acc+1e-10)&(scores.exact>=0)&(scores.acc<=1)).all()
    assert np.isfinite(scores.ce).all()
    for n in (8,12,16):
        block = scores[scores.length==n]
        assert set(map(tuple,block[keys].values))==set(expected)
        assert (block.n_tokens==(n-1)*2048).all()
    assert len(scores)==3*len(expected)
    scores = scores.merge(speed,on=keys,validate='many_to_one')
    join = ['task','length','seed']
    base = scores[scores.variant=='base'][join+['acc','auc200']].rename(
        columns={'acc':'base_acc','auc200':'base_auc200'})
    scores = scores.merge(base,on=join,validate='many_to_one')
    scores['delta_pp'] = (scores.acc-scores.base_acc)*100
    scores['auc_delta_pp'] = (scores.auc200-scores.base_auc200)*100
    scores.to_csv(root/'paired.csv',index=False)
    summary = scores.groupby(['task','variant','length'],sort=False).agg(
        seeds=('seed','size'),parameters=('parameters','first'),
        acc=('acc','mean'),sd=('acc','std'),worst=('acc','min'),best=('acc','max'),
        exact=('exact','mean'),exact_sd=('exact','std'),ce=('ce','mean'),
        delta_pp=('delta_pp','mean'),delta_sd_pp=('delta_pp','std'),
        early_auc=('auc200','mean'),early_sd=('auc200','std'),auc_delta_pp=('auc_delta_pp','mean'),
        reached=('reach95','count'),median_step_if_reached=('reach95','median'),
        tile_acc=('tile_acc','mean')).reset_index()
    assert (summary.seeds==len(SEEDS)).all()
    summary.to_csv(root/'summary.csv',index=False)
    print(summary[summary.length==8][['task','variant','acc','sd','exact','early_auc','reached','median_step_if_reached']].round(4).to_string(index=False))
    # Interaction of deleting both residuals, in percentage points.
    wide = scores[scores.length==8].pivot(index=['task','seed'],columns='variant',values='acc')
    r = wide[['base','no_attn_skip','no_ffn_skip','no_skip']].copy()
    r['interaction_pp'] = 100*(r.no_skip-r.no_attn_skip-r.no_ffn_skip+r.base)
    r.to_csv(root/'residuals.csv')
    sw = pd.read_csv(root/'switch.csv')
    assert len(sw)==2*len(scores[scores.task=='switch'])
    sh = sw.groupby(['variant','length','branch'])[['acc','wrong_rule','change','both']].agg(['mean','std'])
    sh.columns = ['_'.join(k) for k in sh.columns]
    sh.to_csv(root/'switch_summary.csv')
    heads = pd.read_csv(root/'heads.csv')
    assert len(heads)==2*len(SEEDS)*8*2
    assert np.allclose(heads.acc-heads.muted,heads['drop'])
    heads.loc[heads.groupby(['variant','seed','branch'])['drop'].idxmax()].to_csv(root/'max_drop.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs'))
    summarize(parser.parse_args().out)
