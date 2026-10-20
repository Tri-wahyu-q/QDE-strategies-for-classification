from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau


def _scope(df,scope):
    q=df[(df.status=='OK') & (df.encoding_group!='classical')].copy()
    if scope=='primary10':q=q[q.encoding_group.eq('primary')]
    return q

def dataset_performance(results,classifier,scope='primary10'):
    q=_scope(results,scope); q=q[q.classifier.eq(classifier)]
    agg={'macro_f1':'mean','accuracy':'mean'}
    for c in ['n_qubits','transpiled_depth','twoq_gate_count','state_preparation_cost']:
        if c in q.columns:agg[c]='mean'
    ds=q.groupby(['dataset','encoding'],as_index=False).agg(agg)
    ds['dataset_rank']=ds.groupby('dataset').macro_f1.rank(ascending=False,method='average')
    return ds

def cross_dataset_ranking(results,classifier,scope='primary10'):
    ds=dataset_performance(results,classifier,scope); rows=[]
    for enc,g in ds.groupby('encoding'):
        row={'classifier':classifier,'scope':scope,'encoding':enc,'n_datasets':g.dataset.nunique(),'mean_macro_f1':g.macro_f1.mean(),'mean_accuracy':g.accuracy.mean(),'average_rank':g.dataset_rank.mean(),'wins':int((g.dataset_rank==1).sum()),'top3':int((g.dataset_rank<=3).sum())}
        for c in ['n_qubits','transpiled_depth','twoq_gate_count','state_preparation_cost']:
            if c in g:row['mean_'+c]=g[c].mean()
        rows.append(row)
    out=pd.DataFrame(rows).sort_values(['average_rank','mean_macro_f1','mean_accuracy'],ascending=[True,False,False]).reset_index(drop=True); out.insert(0,'cross_dataset_rank',np.arange(1,len(out)+1)); return out

def dataset_specific_recommendations(results,classifier,scope='primary10'):
    ds=dataset_performance(results,classifier,scope); rows=[]
    for d,g in ds.groupby('dataset',sort=False):
        g=g.sort_values(['macro_f1','accuracy'],ascending=[False,False]); r=g.iloc[0]; rows.append({'dataset':d,'classifier':classifier,'scope':scope,'recommended_encoding':r.encoding,'macro_f1':r.macro_f1,'accuracy':r.accuracy,'runner_up':g.iloc[1].encoding if len(g)>1 else None,'delta_f1_to_runner_up':float(r.macro_f1-g.iloc[1].macro_f1) if len(g)>1 else np.nan})
    return pd.DataFrame(rows)

def cross_classifier_consistency(results,scope='primary10'):
    q=_scope(results,scope); clfs=sorted(q.classifier.unique())
    if len(clfs)<2:return pd.DataFrame()
    a,b=clfs[:2]; A=dataset_performance(q,a,scope); B=dataset_performance(q,b,scope); rows=[]
    for ds in sorted(set(A.dataset)&set(B.dataset)):
        x=A[A.dataset.eq(ds)][['encoding','macro_f1']].rename(columns={'macro_f1':'a'}); y=B[B.dataset.eq(ds)][['encoding','macro_f1']].rename(columns={'macro_f1':'b'}); z=x.merge(y,on='encoding'); ra=z.a.rank(ascending=False,method='average'); rb=z.b.rank(ascending=False,method='average'); sp=spearmanr(ra,rb).statistic; kt=kendalltau(ra,rb).statistic; topa=z.sort_values('a',ascending=False).encoding.tolist(); topb=z.sort_values('b',ascending=False).encoding.tolist(); rows.append({'dataset':ds,'scope':scope,'classifier_A':a,'classifier_B':b,'spearman_rank_corr':float(sp),'kendall_tau':float(kt),'top1_agreement':bool(topa[0]==topb[0]),'top3_jaccard':len(set(topa[:3])&set(topb[:3]))/len(set(topa[:3])|set(topb[:3]))})
    return pd.DataFrame(rows)
