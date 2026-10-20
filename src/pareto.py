from __future__ import annotations
import numpy as np
import pandas as pd
PARETO_COLUMNS=['macro_f1','accuracy','n_qubits','transpiled_depth','twoq_gate_count','state_preparation_cost']
PARETO_MAXIMIZE=[True,True,False,False,False,False]

def pareto_mask(values,maximize):
    V=np.asarray(values,float); keep=np.ones(len(V),bool); W=V*np.array([1 if m else -1 for m in maximize],float)
    for i in range(len(V)):
        if not np.isfinite(W[i]).all():keep[i]=False;continue
        for j in range(len(V)):
            if i!=j and np.isfinite(W[j]).all() and np.all(W[j]>=W[i]) and np.any(W[j]>W[i]):keep[i]=False;break
    return keep

def dataset_level_resource_performance(results,classifier=None,scope='extended19'):
    df=results[(results.status=='OK') & (results.encoding_group!='classical')].copy()
    if classifier is not None:df=df[df.classifier.eq(classifier)]
    if scope=='primary10':df=df[df.encoding_group.eq('primary')]
    agg={c:'mean' for c in PARETO_COLUMNS if c in df.columns}; return df.groupby(['dataset','encoding','classifier'],as_index=False).agg(agg)

def build_global_pareto(results,classifier=None,scope='extended19',mode_name=None):
    ds=dataset_level_resource_performance(results,classifier,scope); agg={c:'mean' for c in PARETO_COLUMNS if c in ds.columns}; g=ds.groupby(['encoding','classifier'],as_index=False).agg(agg); g['n_datasets']=ds.groupby(['encoding','classifier']).dataset.nunique().reindex(pd.MultiIndex.from_frame(g[['encoding','classifier']])).to_numpy(); g['pareto_optimal']=pareto_mask(g[PARETO_COLUMNS].values,PARETO_MAXIMIZE) if all(c in g for c in PARETO_COLUMNS) else False
    if mode_name is not None:g.insert(0,'mode',mode_name)
    return g

def build_dataset_pareto(results,classifier=None,scope='extended19',mode_name=None):
    ds=dataset_level_resource_performance(results,classifier,scope); out=[]
    for (dataset,clf),g in ds.groupby(['dataset','classifier'],sort=False):
        q=g.copy(); q['pareto_optimal']=pareto_mask(q[PARETO_COLUMNS].values,PARETO_MAXIMIZE); out.append(q)
    out=pd.concat(out,ignore_index=True) if out else pd.DataFrame()
    if len(out) and mode_name is not None:out.insert(0,'mode',mode_name)
    return out
