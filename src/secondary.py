from __future__ import annotations
import numpy as np
import pandas as pd
from .datasets import primary_cohort,nested_budget_indices
from .benchmark import iter_primary_outer_splits,selection_seed,_inner_projected_search,_projected_svc,_metrics
from .preprocessing import FoldPreprocessor
from .quantum_projection import project_batch
from .encodings import fixed_encoding_config,qubit_count_for_encoding


def run_fixed_projected_secondary(root,cfg,dataset,encoding,dimension,run_paths,budget=None,outer_repeats=None):
    X,y,meta,_=primary_cohort(root,dataset,cfg)
    if budget is not None:
        idx=nested_budget_indices(y,[int(budget)],int(cfg['cohort_seed']))[int(budget)]
        if idx is None:return pd.DataFrame([{'status':'INSUFFICIENT_N','dataset':dataset,'encoding':encoding,'budget':budget,'dimension':dimension}])
        X=X[idx];y=y[idx]
    if X.shape[1]<int(dimension):return pd.DataFrame([{'status':'DIMENSION_INFEASIBLE','dataset':dataset,'encoding':encoding,'budget':budget,'dimension':dimension}])
    q=qubit_count_for_encoding(encoding,dimension); guard=cfg.get('resource_guard',{})
    if q>int(guard.get('max_primary_qubits',8)):
        return pd.DataFrame([{'status':'RESOURCE_ONLY','dataset':dataset,'encoding':encoding,'budget':budget,'dimension':dimension,'n_qubits':q}])
    reps=int(outer_repeats or cfg.get('sample_size_outer_repeats',3)); rows=[]; ec=fixed_encoding_config(cfg,encoding)
    for repeat,fold,split_seed,tr,te in iter_primary_outer_splits(X,y,cfg,dataset,reps,cfg['outer_folds']):
        seed=selection_seed(split_seed,fold); search=np.asarray(tr); _,C,gamma,inf1,inacc,_,_= _inner_projected_search(root,cfg,dataset,encoding,X,y,search,dimension,[ec],seed,run_paths['cache']/'secondary'/dataset/encoding,'secondary',repeat,fold); pp=FoldPreprocessor(dimension,encoding,seed); Ptr=pp.fit_transform(X[tr]);Pte=pp.transform(X[te]);Ztr,_,_=project_batch(root,encoding,Ptr,cfg,encoding_config=ec,seed=seed);Zte,_,_=project_batch(root,encoding,Pte,cfg,encoding_config=ec,seed=seed+1);m=_projected_svc(C,gamma,cfg);m.fit(Ztr,y[tr]);rows.append({'status':'OK','dataset':dataset,'encoding':encoding,'classifier':'PROJECTED_RBF','budget':int(len(y)) if budget is None else int(budget),'dimension':int(dimension),'repeat':repeat,'fold':fold,'inner_macro_f1':inf1,'inner_accuracy':inacc,**_metrics(m,Zte,y[te])})
    return pd.DataFrame(rows)
