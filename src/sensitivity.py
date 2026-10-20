from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .datasets import primary_cohort,search_subset_indices
from .benchmark import iter_primary_outer_splits,selection_seed,_inner_projected_search,_projected_svc,_metrics
from .preprocessing import FoldPreprocessor
from .quantum_projection import project_batch
from .encodings import fixed_encoding_config
from .utils import atomic_parquet,config_hash,stable_hash


def run_observation_budget_condition(root,cfg,dataset,encoding,scheme,dimension,run_paths,force=False):
    root=Path(root); X,y,meta,source_idx=primary_cohort(root,dataset,cfg); reps=int(cfg['observation_budget_sensitivity'].get('outer_repeats',2)); folds=int(cfg['outer_folds']); outdir=run_paths['raw']/'observation_budget'; outdir.mkdir(parents=True,exist_ok=True); out=outdir/f'{dataset}_{encoding}_{scheme}.parquet'
    if out.exists() and not force:return pd.read_parquet(out)
    ec=fixed_encoding_config(cfg,encoding); rows=[]
    for repeat,fold,split_seed,tr,te in iter_primary_outer_splits(X,y,cfg,dataset,reps,folds):
        seed=selection_seed(split_seed,fold); search=search_subset_indices(y,tr,dataset,cfg,seed); _,C,gamma,inner_f1,inner_acc,_,inner_t=_inner_projected_search(root,cfg,dataset,encoding,X,y,search,dimension,[ec],seed,run_paths['cache']/'obs_budget'/dataset/encoding/scheme,'observation_budget',repeat,fold,measurement_scheme=scheme); pp=FoldPreprocessor(dimension,encoding,seed); Ptr=pp.fit_transform(X[tr]); Pte=pp.transform(X[te]); Ztr,_,t1=project_batch(root,encoding,Ptr,cfg,encoding_config=ec,seed=seed,measurement_scheme=scheme); Zte,_,t2=project_batch(root,encoding,Pte,cfg,encoding_config=ec,seed=seed+1,measurement_scheme=scheme); m=_projected_svc(C,gamma,cfg); m.fit(Ztr,y[tr]); rows.append({'run_id':cfg['run_id'],'run_config_hash':config_hash(cfg),'dataset':dataset,'encoding':encoding,'scheme':scheme,'observation_budget':int(Ztr.shape[1]),'repeat':repeat,'fold':fold,'classifier':'PROJECTED_RBF','status':'OK','inner_macro_f1':inner_f1,'inner_accuracy':inner_acc,'projection_time_s':inner_t+t1+t2,**_metrics(m,Zte,y[te])})
    df=pd.DataFrame(rows); atomic_parquet(df,out); return df
