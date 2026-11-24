# -*- coding: utf-8 -*-
"""Full architecture-balanced NASBench-201 accuracy EDA from extracted pickle data."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
SOURCE=OUT/'nb201_full_accuracy_by_arch.csv'
d=pd.read_csv(SOURCE,dtype={'hp':str})
assert len(d)==281250 and d.architecture_index.nunique()==15625
assert not d.duplicated(['architecture_index','hp','dataset','split']).any()
assert d.mean_accuracy_percent.between(0,100).all()
assert (d.groupby('architecture_index').size()==18).all()
print('FULL NASBench-201:',len(d),'architecture-budget-dataset-split rows',
      d.architecture_index.nunique(),'architectures',flush=True)

def as_md(df):
    frame=df.fillna('').astype(str)
    cols=list(frame.columns)
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in frame.values: lines.append('| '+' | '.join(row)+' |')
    return '\n'.join(lines)

q05=lambda s:s.quantile(.05)
q25=lambda s:s.quantile(.25)
q75=lambda s:s.quantile(.75)
q95=lambda s:s.quantile(.95)
summ=(d.groupby(['dataset','split','hp']).mean_accuracy_percent
      .agg(['count','mean','std','min','median','max',q05,q25,q75,q95]).reset_index())
summ.columns=['dataset','split','hp','architectures','mean','std','min','median','max','p05','p25','p75','p95']
summ=summ[['dataset','split','hp','architectures','mean','median','std','p05','p25','p75','p95','min','max']]
summ.to_csv(OUT/'nb201_full_eda_summary.csv',index=False)
print('FULL SUMMARY (%)\n',summ.round(3).to_string(index=False),flush=True)

datasets=[
 ('cifar10-valid','x-valid','ori-test','CIFAR-10 / valid protocol',10.0),
 ('cifar100','x-valid','x-test','CIFAR-100',1.0),
 ('ImageNet16-120','x-valid','x-test','ImageNet16-120',100.0/120.0)]
ranks=[];tops=[];gaps=[];chance_rows=[]
for ds,vs,ts,title,chance in datasets:
    df=d[(d.dataset==ds)&(d.split==vs)]
    wide=df.pivot(index='architecture_index',columns='hp',values='mean_accuracy_percent')
    assert len(wide)==15625 and wide[['12','200']].notna().all().all()
    spearman=float(wide['12'].corr(wide['200'],method='spearman'))
    ranks.append({'dataset':ds,'split':vs,'n_architectures':15625,
                  'pearson_12_vs_200':float(wide['12'].corr(wide['200'])),
                  'spearman_12_vs_200':spearman})
    val200=df[df.hp=='200'].sort_values('mean_accuracy_percent',ascending=False)
    test=d[(d.dataset==ds)&(d.hp=='200')&(d.split==ts)][['architecture_index','mean_accuracy_percent']]
    test=test.rename(columns={'mean_accuracy_percent':'test_accuracy_percent'})
    merged=val200[['architecture_index','architecture','n_trials','mean_accuracy_percent',
                  'std_accuracy_percent']].merge(test,on='architecture_index',validate='one_to_one')
    assert len(merged)==15625
    merged=merged.rename(columns={'mean_accuracy_percent':'validation_accuracy_percent',
                                  'std_accuracy_percent':'validation_trial_std'})
    merged.insert(0,'dataset',ds)
    tops.extend(merged.head(10).to_dict('records'))
    difference=merged.validation_accuracy_percent-merged.test_accuracy_percent
    gaps.append({'dataset':ds,'n_architectures':len(merged),
       'mean_validation_minus_test_pp':float(difference.mean()),
       'median_validation_minus_test_pp':float(difference.median()),
       'pct_validation_higher_than_test':100*float((difference>0).mean())})
    within=(merged.validation_accuracy_percent<=chance+1)
    chance_rows.append({'dataset':ds,'chance_percent':chance,
      'threshold_percent':chance+1,'n_architectures_within_threshold':int(within.sum()),
      'pct_within_threshold':100*float(within.mean())})
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.hist(wide['12'].to_numpy(),bins=55,alpha=.55,label='12-epoch HP',density=True)
    ax.hist(wide['200'].to_numpy(),bins=55,alpha=.55,label='200-epoch HP',density=True)
    ax.axvline(chance,color='gray',linestyle=':',linewidth=1,label='Chance accuracy')
    ax.set(title=title+' — all 15,625 architectures',xlabel='Validation accuracy (%)',ylabel='Density')
    ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/('nb201_hist_'+ds+'.png'),dpi=150,bbox_inches='tight')
    plt.show()
    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter(wide['12'],wide['200'],s=3,alpha=.17,rasterized=True)
    ax.set(title=title+' — 12 vs 200 (Spearman {:.3f})'.format(spearman),
           xlabel='HP 12 validation accuracy (%)',ylabel='HP 200 validation accuracy (%)')
    ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(FIG/('nb201_scatter_'+ds+'.png'),dpi=150,bbox_inches='tight')
    plt.show()

ranking=pd.DataFrame(ranks)
ranking.to_csv(OUT/'nb201_full_rank_correlations.csv',index=False)
top=pd.DataFrame(tops)
top.to_csv(OUT/'nb201_full_best_architectures.csv',index=False)
gap=pd.DataFrame(gaps)
gap.to_csv(OUT/'nb201_full_generalization.csv',index=False)
chance=pd.DataFrame(chance_rows)
chance.to_csv(OUT/'nb201_full_chance_level.csv',index=False)

trial_counts=(d.groupby(['hp','dataset','split','n_trials']).size()
              .rename('n_architectures').reset_index())
trial_counts.to_csv(OUT/'nb201_full_trials_distribution.csv',index=False)
trial_std=(d[d.n_trials>=2].groupby(['hp','dataset','split']).std_accuracy_percent
           .agg(['count','mean','median','max']).reset_index())
trial_std.to_csv(OUT/'nb201_full_trial_variability.csv',index=False)
fig,ax=plt.subplots(figsize=(9,4.5))
slist=[];labels=[]
for ds,vs,ts,title,chance_level in datasets:
    x=d[(d.dataset==ds)&(d.hp=='200')&(d.split==vs)&(d.n_trials>=2)].std_accuracy_percent.dropna()
    if len(x)>0:
        slist.append(x.to_numpy());labels.append(title)
if slist:
    ax.boxplot(slist,labels=labels,showfliers=False)
    ax.set(title='NASBench-201 trial-to-trial std (HP 200)',
           ylabel='Std accuracy (percentage points)')
    ax.tick_params(axis='x',labelrotation=8);fig.tight_layout()
    fig.savefig(FIG/'nb201_trial_std_boxplot.png',dpi=150,bbox_inches='tight')
    plt.show()
else:plt.close(fig)

transfer=d[(d.hp=='200') & (
   ((d.dataset=='cifar10-valid')&(d.split=='x-valid')) |
   ((d.dataset=='cifar100')&(d.split=='x-valid')) |
   ((d.dataset=='ImageNet16-120')&(d.split=='x-valid'))
)].pivot(index='architecture_index',columns='dataset',values='mean_accuracy_percent')
assert transfer.shape==(15625,3)
cross=transfer.corr(method='spearman')
cross.to_csv(OUT/'nb201_full_cross_dataset_spearman.csv')

print('SPEARMAN HP12 vs HP200\n',ranking.round(4).to_string(index=False),flush=True)
print('VALIDATION-TEST GAP\n',gap.round(3).to_string(index=False),flush=True)
print('CHANCE-LEVEL NEAR (within +1pp)\n',chance.round(3).to_string(index=False),flush=True)
print('TOP ARCHITECTURES\n',top.groupby('dataset').head(3)[
  ['dataset','architecture_index','validation_accuracy_percent','test_accuracy_percent','n_trials']
].round(3).to_string(index=False),flush=True)
print('CROSS-DATASET SPEARMAN\n',cross.round(4).to_string(),flush=True)
print('TRIAL COUNTS, selected validation split\n',trial_counts[
 trial_counts.split=='x-valid'
].to_string(index=False),flush=True)

report=[
 '# NASBench-201: full accuracy EDA','',
 'Source: datas/NAS-Bench-201-v1_1-096897.pth; results extracted by streaming pickle opcode, no torch.load.',
 'Complete: 15,625 architectures x 18 accuracy groups = 281,250 groups; 12/200 training HP.',
 'Accuracy in percent. Each architecture has its trials averaged first; distribution statistics are computed over architectures.',
 '',
 '## Distributions by dataset / split / budget','',
 as_md(summ[['dataset','split','hp','architectures','mean','median','std','p05','p95','min','max']].round(3)),
 '',
 '## HP 12 vs HP 200 rank correlation (validation)','',as_md(ranking.round(4)),
 '',
 'Important: HP=12 and HP=200 use separate training configurations, not epochs from an identical training trajectory.',
 '',
 '## Generalization gap within same protocol (HP=200)','',as_md(gap.round(3)),
 '',
 '## Chance-level diagnostic, validation HP=200, within chance + 1 percentage point','',as_md(chance.round(3)),
 '',
 '## Top architectures selected ONLY by validation (HP=200)','',
 as_md(top.groupby('dataset').head(3)[
 ['dataset','architecture_index','validation_accuracy_percent','test_accuracy_percent','n_trials']].round(3)),
 '',
 '## Cross-dataset Spearman of validation rankings (HP=200)','',
 as_md(cross.reset_index().round(3)),
 '',
 '## Notes','',
 '- CIFAR-10: validation = cifar10-valid/x-valid, test = cifar10-valid/ori-test, both under same training protocol.',
 '- cifar10/ori-test uses another CIFAR-10 training protocol that trains on train+validation; do not mix its results in a validation-test gap.',
 '- CIFAR-100 and ImageNet16-120: validation=x-valid, test=x-test.',
 '- Where n_trials=1, trial standard deviation is undefined and represented as NaN.',
 '- Three datasets have different numbers of classes and difficulty; do not compare raw accuracy as a direct algorithm score.',
 '- Avoid test-set selection bias: choose architectures using validation, report test only afterwards.',
 '',
 '## Outputs','',
 '- nb201_full_accuracy_by_arch.csv; nb201_full_eda_summary.csv; nb201_full_rank_correlations.csv',
 '- nb201_full_best_architectures.csv; nb201_full_generalization.csv',
 '- nb201_full_trials_distribution.csv; nb201_full_trial_variability.csv',
 '- nb201_full_chance_level.csv; nb201_full_cross_dataset_spearman.csv; figures/nb201_*.png']
(OUT/'nb201_full_eda_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
print('DONE: Full EDA summary, tables, plots and report saved under',OUT,flush=True)
