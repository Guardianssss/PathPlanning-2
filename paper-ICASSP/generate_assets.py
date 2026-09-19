"""ICASSP assets from the long manuscript and its frozen experiment cohorts.

Contract: overview separates learned priorities from feasible tree decisions;
convergence shows within-planner improvement on runs successful at all budgets.
No synthetic observations, new experiment runs, or changed cohort definitions.
"""
from pathlib import Path
import sys, re, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'paper/scripts'))
from result_cohorts import fixed_budget_common_success_runs

OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Arial', 'font.size':9.2,
    'axes.labelsize':9.2, 'xtick.labelsize':9.2, 'ytick.labelsize':9.2,
    'legend.fontsize':9.2, 'pdf.fonttype':42, 'ps.fonttype':42,
    'svg.fonttype':'none', 'axes.spines.top':False, 'axes.spines.right':False})

def save(fig, name):
    # Preserve physical dimensions: do not crop and then rescale in LaTeX.
    fig.savefig(OUT/f'{name}.pdf')
    fig.savefig(OUT/f'{name}.svg')
    fig.savefig(OUT/f'{name}.png',dpi=300)
    plt.close(fig)

def overview():
    fig,ax=plt.subplots(figsize=(178/25.4,48/25.4))
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,178),ylim=(0,48)); ax.axis('off')
    def box(x,y,text,face):
        ax.add_patch(FancyBboxPatch((x,y),38,14,boxstyle='round,pad=0.3,rounding_size=1',
            facecolor=face,edgecolor='#3F4C58',linewidth=.8))
        ax.text(x+19,y+7,text,ha='center',va='center',fontsize=9.2,linespacing=1.15)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,linewidth=.9,color='#3F4C58'))
    xs=[2,47,92,137]
    ax.text(2,46,'Offline: learn a wind- and goal-conditioned spatial prior',va='top',weight='bold',fontsize=9.2)
    for x,t in zip(xs,['CFD + geometry\nEnergy A* paths','12-channel patch\n8 spatial + 4 goal','Center + context\n+ goal encoding','Membership logit\nBCE + ranking loss']):
        box(x,27,t,'#EAF1F6')
    for a,b in zip(xs[:-1],xs[1:]): arrow((a+38,34),(b,34))
    ax.text(2,22,'Online: prioritize candidates; retain directed energy optimization',va='center',weight='bold',fontsize=9.2)
    for x,t in zip(xs,['Tree-leaf anchors\nMultiscale pool (30)','CNN Top-8\nOriginal requests','Step projection\nCollision filter\nReuse queue (up to 6)','Energy parent\nselection + rewiring']):
        box(x,2,t,'#FCF1DF' if x==47 else '#F4F5F6')
    for a,b in zip(xs[:-1],xs[1:]): arrow((a+38,9),(b,9))
    save(fig,'overview')

def convergence():
    cohorts,counts=fixed_budget_common_success_runs(ROOT/'3D/benchmark_results/paper_final_2026')
    methods=[('informed_rrt_star','Informed RRT*','#737373','o','-'),
        ('rrt_sharp','RRT#','#377EB8','s','--'),('vfrrt','VF-RRT (adapted)','#202020','^',':'),
        ('wind_cone_rrt_star','Wind-Cone','#008080','D','-.'),('cnn_rrt_star','WING-RRT*','#C47A00','v','-')]
    fig,ax=plt.subplots(figsize=(86/25.4,68/25.4))
    fig.subplots_adjust(left=.20,right=.97,bottom=.40,top=.96)
    records=[]
    for key,label,color,marker,style in methods:
        means=[]; low=[]; high=[]
        for budget in (300,600,1000):
            frame=cohorts[(budget,key)]
            grouped=frame.groupby('map')['energy'].mean()
            assert grouped.notna().all(), 'Unexpected missing map-level energy'
            values=grouped.to_numpy(float)
            rng=np.random.RandomState(42+budget)
            boot=values[rng.randint(0,len(values),size=(10000,len(values)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975]); mean=frame.energy.mean()
            means.append(mean);low.append(lo);high.append(hi)
            records.append(dict(planner=key,budget=budget,energy_mean=mean,ci_low=lo,ci_high=hi,
                common_runs=counts[key],geometry_count=len(values)))
        ax.errorbar([300,600,1000],means,yerr=[np.array(means)-low,np.array(high)-means],
            color=color,marker=marker,linestyle=style,linewidth=1.2,markersize=3.5,capsize=2,label=label)
    ax.set(xlabel='Iteration budget',ylabel='Modeled energy (J)',xticks=[300,600,1000])
    ax.grid(axis='y',alpha=.22)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),
        ncol=2,frameon=False,handlelength=1.5,columnspacing=.5,labelspacing=.3)
    pd.DataFrame(records).to_csv(OUT/'convergence-source.csv',index=False)
    save(fig,'convergence')

if __name__=='__main__':
    overview(); convergence()
