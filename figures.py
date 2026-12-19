"""Regenerate all figures from the CSV files; no checkpoints needed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path('runs'))
root=p.parse_args().out
folder=root/'figures'
folder.mkdir(exist_ok=True)
d=pd.read_csv(root/'summary.csv')
raw=pd.read_csv(root/'paired.csv')
curves=pd.read_csv(root/'curves.csv')
tasks=['previous','lookup','switch']
labels={'base':'Baseline (4 heads)','h1':'1 head','h2':'2 heads','h8':'8 heads',
        'no_pos':'No positions','relative1':'Relative bias ×1','relative':'Relative bias ×5',
        'no_attn_skip':'No attention skip','no_ffn_skip':'No FFN skip','no_skip':'No skips',
        'no_norm':'No LayerNorm','no_mlp':'No FFN','linear_mlp':'FFN without GELU'}
ink='#142D40'
blue,teal,orange,red,purple='#225D9F','#077F72','#CB7114','#B84049','#754E9B'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C1CDD3',
        'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','svg.fonttype':'none',
        'legend.frameon':False,'axes.axisbelow':True,'grid.color':'#E5EBEF'})
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(folder/f'{name}.{ext}',bbox_inches='tight',pad_inches=.18,dpi=190,facecolor='white')
    plt.close(fig)

def style(ax):
    ax.set_ylim(-.025,1.04)
    ax.set_yticks(np.linspace(0,1,6))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='y')

def panel(ax,mat,rows,cols,title,cmap):
    ax.imshow(mat,vmin=0,vmax=1,aspect='auto',cmap=cmap)
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(rows)),rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    ax.set_title(title,pad=14,fontsize=12)
    for (r,c),x in np.ndenumerate(mat):
        ax.text(c,r,f'{100*x:.1f}',color='white' if x>.64 else ink,ha='center',va='center')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.hlines(np.arange(.5,len(rows),1),-.5,len(cols)-.5,color='white',lw=1)
    ax.vlines(np.arange(.5,len(cols),1),-.5,len(rows)-.5,color='white',lw=1)

fig,axes=plt.subplots(1,3,figsize=(12,6.1),gridspec_kw={'wspace':.085})
for i,(ax,metric,length,title,color) in enumerate(zip(axes,['early_auc','acc','acc'],[8,8,16],
        ['Early validation · L = 8','Test · L = 8','Test · L = 16'],[purple,teal,blue])):
    arr=d[d.length==length].pivot(index='variant',columns='task',values=metric).loc[list(labels),tasks]
    panel(ax,arr.to_numpy(),list(labels.values()) if not i else ['']*len(labels),
          ['Previous','Lookup','Switch'],title,LinearSegmentedColormap.from_list('tone',['#F5F7F8',color]))
    ax.hlines([3.5,6.5,9.5],-.5,2.5,color='white',lw=3)
fig.text(.125,.045,'Token accuracy (%) averaged across five seeds. Early validation averages steps 0–200 by trapezoidal integration. Tests use step 800.',fontsize=9)
save(fig,'01_overview')

fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
for ax,task in zip(axes,tasks):
    sub=d[d.task==task]
    for v,color,marker in [('base',blue,'o'),('relative',teal,'s'),('relative1',orange,'^'),('no_pos',purple,'D')]:
        a=sub[sub.variant==v].sort_values('length')
        ax.plot(a.length,a.acc,marker=marker,color=color,lw=2,ms=5,label='Absolute · interpolation' if v=='base' else labels[v])
        ax.fill_between(a.length.to_numpy(),(a.acc-a.sd).clip(0,1).to_numpy(),(a.acc+a.sd).clip(0,1).to_numpy(),color=color,alpha=.13)
        if v=='base':
            ax.plot(a.length,a.tile_acc.fillna(a.acc),'--x',color=red,lw=1.7,label='Absolute · repetition')
    ax.set_xticks([8,12,16])
    ax.set_title(task.title())
    ax.set_xlabel('Sequence length')
    style(ax)
axes[0].set_ylabel('Test token accuracy')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,fontsize=9)
fig.subplots_adjust(bottom=.26,wspace=.14)
save(fig,'02_length')

fig,axes=plt.subplots(2,3,figsize=(12,6.4),sharey=True)
for col,task in enumerate(tasks):
    ax=axes[0,col]
    for v,color in [('base',blue),('relative',teal),('h1',orange),('h8',purple),('no_pos',red)]:
        a=curves[(curves.task==task)&(curves.variant==v)&(curves.step<=320)]
        g=a.groupby('step').val_acc
        mu,sd=g.mean().to_numpy(),g.std().to_numpy()
        ax.plot(g.mean().index,mu,color=color,lw=1.9,label=labels[v])
        ax.fill_between(g.mean().index,(mu-sd).clip(0,1),(mu+sd).clip(0,1),color=color,alpha=.10)
    ax.set_title(task.title())
    ax.set_xticks([0,80,160,240,320])
    style(ax)
    ax=axes[1,col]
    for v,color in [('base',blue),('no_ffn_skip',teal),('no_attn_skip',red),('no_skip',orange)]:
        a=curves[(curves.task==task)&(curves.variant==v)]
        g=a.groupby('step').val_acc
        mu=g.mean()
        ax.plot(mu.index,mu,color=color,lw=2,label=labels[v])
        if v=='no_attn_skip':
            for _,f in a.groupby('seed'):
                ax.plot(f.step,f.val_acc,color=color,alpha=.24,lw=.85)
    ax.set_xlabel('Optimizer step')
    ax.set_xticks([0,200,400,600,800])
    style(ax)
for i in range(2):
    axes[i,0].set_ylabel('Validation accuracy')
    fig.legend(*axes[i,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,[1.01,.513][i]),ncol=5)
fig.subplots_adjust(top=.88,bottom=.105,hspace=.42,wspace=.13)
save(fig,'03_learning')

fig,axes=plt.subplots(1,3,figsize=(12,3.85),sharey=True)
for col,task in enumerate(tasks):
    ax=axes[col]
    variants=['base','no_ffn_skip','no_attn_skip','no_skip']
    m=raw[(raw.task==task)&(raw.length==8)].pivot(index='seed',columns='variant',values='acc')[variants]
    x=np.arange(4)
    for j,(_,row) in enumerate(m.iterrows()):
        ax.plot(x+.04*(j-2),row.to_numpy(),lw=1,color='#93A7B5',alpha=.7,zorder=1)
    for j,color in enumerate([blue,teal,red,orange]):
        ax.scatter(j+.04*(np.arange(5)-2),m.iloc[:,j],color=color,s=30,zorder=2)
        ax.hlines(m.iloc[:,j].mean(),j-.21,j+.21,lw=2,color=ink,zorder=3)
    style(ax)
    ax.set_ylim(-.025,1.08)
    ax.set_title(task.title())
    ax.set_xticks(x,['Both','Attention\nonly','FFN\nonly','Neither'])
    ax.set_xlabel('Residual paths kept')
axes[0].set_ylabel('Test token accuracy')
fig.subplots_adjust(wspace=.13,bottom=.24)
save(fig,'04_residuals')

probe=pd.read_csv(root/'probe.csv')
fig,axes=plt.subplots(1,2,figsize=(9.8,3.85),sharey=True)
for ax,v in zip(axes,['base','relative']):
    for name,color in [('previous',orange),('lookup',blue)]:
        b=probe[(probe.variant==v)&(probe.branch==name)]
        for metric,ls,lab in [('selected_acc','-','Ranked'),('uniform_acc','--','Uniform')]:
            g=b.groupby('k')[metric].mean()
            ax.plot(g.index,g,color=color,linestyle=ls,marker='o' if ls=='-' else 'x',
                    lw=2,label=f'{name.title()} · {lab}')
    ax.set_xticks(np.arange(5))
    style(ax)
    ax.set_xlabel('Number of first-layer heads muted')
    ax.set_title(labels[v])
axes[0].set_ylabel('Conflict accuracy')
fig.subplots_adjust(bottom=.29,wspace=.1)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=9)
save(fig,'05_interventions')

fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
sw=pd.read_csv(root/'switch_summary.csv')
for ax,v in zip(axes,['base','no_pos','relative']):
    for branch,color in [('previous',orange),('lookup',blue)]:
        b=sw[(sw.variant==v)&(sw.branch==branch)]
        ax.plot(b.length,b.acc_mean,lw=2,color=color,marker='o',label=branch.title())
    b=sw[sw.variant==v].groupby('length').both_mean.mean()
    ax.plot(b.index,b,lw=1.8,color=teal,ls='--',marker='x',label='Both settings correct')
    ax.set_xticks([8,12,16])
    ax.set_title(labels[v])
    ax.set_xlabel('Sequence length')
    style(ax)
axes[0].set_ylabel('Conflict accuracy')
fig.subplots_adjust(bottom=.27,wspace=.12)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3)
save(fig,'06_switch')
