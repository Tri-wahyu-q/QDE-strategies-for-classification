from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import skew,kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from .datasets import primary_cohort
from .benchmark import iter_primary_outer_splits


def dataset_meta_features(X,y,max_rows=2000,max_corr_features=64,seed=42):
    X=np.asarray(X,float); y=np.asarray(y); rng=np.random.default_rng(int(seed)); idx=np.arange(len(X)) if len(X)<=max_rows else np.sort(rng.choice(len(X),max_rows,replace=False)); Z=X[idx]; n,p=X.shape; classes,counts=np.unique(y,return_counts=True); frac=counts/counts.sum(); std=np.nanstd(Z,axis=0); keep=np.argsort(std)[::-1][:min(p,max_corr_features)]; W=Z[:,keep]
    s=np.nan_to_num(skew(W,axis=0,bias=False),nan=0,posinf=0,neginf=0); k=np.nan_to_num(kurtosis(W,axis=0,bias=False),nan=0,posinf=0,neginf=0)
    if W.shape[1]>1:
        C=np.corrcoef(W,rowvar=False); tri=np.abs(C[np.triu_indices_from(C,1)]); mac=float(np.nanmean(tri)) if len(tri) else 0.0
    else: mac=0.0
    pca_frac=1.0
    try:
        Ws=StandardScaler().fit_transform(W); nc=min(50,Ws.shape[1],max(1,Ws.shape[0]-1)); P=PCA(n_components=nc,svd_solver='auto',random_state=int(seed)).fit(Ws); cum=np.cumsum(P.explained_variance_ratio_); hit=np.where(cum>=.90)[0]; pca_frac=float((hit[0]+1)/p) if len(hit) else 1.0
    except Exception: pass
    return {'log_n':float(np.log1p(n)),'log_p':float(np.log1p(p)),'n_classes':float(len(classes)),'minority_fraction':float(frac.min()),'imbalance_ratio':float(frac.max()/max(frac.min(),1e-12)),'sparsity':float(np.mean(np.abs(Z)<1e-12)),'mean_abs_skew':float(np.mean(np.abs(s))),'mean_abs_kurtosis':float(np.mean(np.abs(k))),'mean_abs_corr':mac,'pca90_fraction':pca_frac}


def build_meta_feature_table(root,cfg,include_outer_train=True):
    rows=[]
    for ds in cfg['datasets']:
        X,y,_,_=primary_cohort(root,ds,cfg); base=dataset_meta_features(X,y,seed=int(cfg['cohort_seed'])); rows.append({'dataset':ds,'repeat':-1,'fold':-1,'split':'full',**base})
        if include_outer_train:
            for r,f,_,tr,_ in iter_primary_outer_splits(X,y,cfg,ds): rows.append({'dataset':ds,'repeat':r,'fold':f,'split':'outer_train',**dataset_meta_features(X[tr],y[tr],seed=int(cfg['cohort_seed'])+r*101+f)})
    return pd.DataFrame(rows)


def _candidate_names(results,scope):
    q=results[(results.status=='OK')&(results.encoding_group!='classical')]
    if scope=='primary10':q=q[q.encoding_group.eq('primary')]
    return sorted(q.encoding.unique())


def evaluate_lodo_selector(root,cfg,results,mode,classifier,scope='extended19',meta_table=None):
    q=results[(results.status=='OK')&(results['mode'].eq(mode))&(results.classifier.eq(classifier))&(results.encoding_group!='classical')].copy()
    if scope=='primary10':q=q[q.encoding_group.eq('primary')]
    candidates=sorted(q.encoding.unique()); perf=q.groupby(['dataset','encoding'],as_index=False).macro_f1.mean().pivot(index='dataset',columns='encoding',values='macro_f1').reindex(index=cfg['datasets'],columns=candidates)
    meta=build_meta_feature_table(root,cfg,True) if meta_table is None else meta_table.copy(); feats=list(cfg['automatic_encoding_selection']['meta_features']); full=meta[meta.split.eq('full')].set_index('dataset'); outer=meta[meta.split.eq('outer_train')]; k=int(cfg['automatic_encoding_selection'].get('k_neighbors',3)); rows=[]
    for target in cfg['datasets']:
        train_ds=[d for d in cfg['datasets'] if d!=target and d in perf.index and perf.loc[d].notna().all()]
        if not train_ds: continue
        scaler=StandardScaler().fit(full.loc[train_ds,feats].to_numpy(float)); A=scaler.transform(full.loc[train_ds,feats].to_numpy(float)); P=perf.loc[train_ds,candidates].to_numpy(float)
        global_mean=np.nanmean(P,axis=0); global_best=candidates[int(np.nanargmax(global_mean))]
        for _,mf in outer[outer.dataset.eq(target)].iterrows():
            x=scaler.transform(mf[feats].to_numpy(float).reshape(1,-1))[0]; dist=np.linalg.norm(A-x,axis=1); kk=min(k,len(train_ds)); nn=np.argsort(dist)[:kk]; w=1.0/(dist[nn]+1e-9); pred=np.average(P[nn],axis=0,weights=w); sel=candidates[int(np.nanargmax(pred))]
            foldrows=q[(q.dataset.eq(target))&(q['repeat'].eq(int(mf['repeat'])))&(q['fold'].eq(int(mf['fold'])))]; actual=foldrows.set_index('encoding').macro_f1; selected_score=float(actual.get(sel,np.nan)); oracle_enc=str(actual.idxmax()) if len(actual) else None; oracle_score=float(actual.max()) if len(actual) else np.nan; global_score=float(actual.get(global_best,np.nan)); rows.append({'mode':mode,'classifier':classifier,'scope':scope,'dataset':target,'repeat':int(mf['repeat']),'fold':int(mf.fold),'selected_encoding':sel,'predicted_score':float(np.nanmax(pred)),'selected_macro_f1':selected_score,'oracle_encoding':oracle_enc,'oracle_macro_f1':oracle_score,'regret_to_oracle':float(oracle_score-selected_score) if np.isfinite(selected_score) else np.nan,'global_best_from_other_datasets':global_best,'global_best_macro_f1':global_score,'gain_vs_global_best':float(selected_score-global_score) if np.isfinite(selected_score) and np.isfinite(global_score) else np.nan,'meta_train_datasets':'|'.join(train_ds),'target_excluded_from_meta_training':target not in train_ds,'k_neighbors':kk})
    return pd.DataFrame(rows)
