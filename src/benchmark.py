from __future__ import annotations
from pathlib import Path
import json, re, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score

from .datasets import primary_cohort,search_subset_indices,validate_cv,nested_budget_indices
from .preprocessing import FoldPreprocessor,ClassicalFoldPreprocessor
from .quantum_projection import project_batch
from .fidelity_kernel import fidelity_kernel
from .encodings import fixed_encoding_config,encoding_configurations,encoding_config_hash,qubit_count_for_encoding,all_quantum_encodings
from .utils import stable_hash,atomic_parquet,config_hash

PROJECTED='PROJECTED_RBF'; FIDELITY='FIDELITY_QSVM'


def _safe_label(x): return re.sub(r'[^A-Za-z0-9_.-]+','_',str(x))
def _seed_token(token): return sum((i+1)*ord(ch) for i,ch in enumerate(str(token)))

def outer_split_seed(cfg,dataset,repeat): return int((int(cfg['random_seed'])+_seed_token(dataset)*1009+int(repeat)*100003)%(2**32-1))
def selection_seed(split_seed,fold): return int((int(split_seed)+(int(fold)+1)*7919+271828)%(2**32-1))

def iter_primary_outer_splits(X,y,cfg,dataset,outer_repeats=None,outer_folds=None):
    reps=int(cfg['outer_repeats'] if outer_repeats is None else outer_repeats); folds=int(cfg['outer_folds'] if outer_folds is None else outer_folds)
    for repeat in range(reps):
        seed=outer_split_seed(cfg,dataset,repeat); cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
        for fold,(tr,te) in enumerate(cv.split(X,y)): yield repeat,fold,seed,np.asarray(tr,int),np.asarray(te,int)


def _inner_cv_indices(y_search,cfg,seed):
    cv=StratifiedKFold(n_splits=int(cfg['inner_folds']),shuffle=True,random_state=int(seed)); return list(cv.split(np.zeros((len(y_search),1)),y_search))

def _svc_pairs(cfg): return [(float(C),float(g)) for C in cfg['svm']['C_grid'] for g in cfg['svm']['gamma_grid']]
def _projected_svc(C,gamma,cfg): return SVC(kernel='rbf',C=float(C),gamma=float(gamma),class_weight=cfg['svm'].get('class_weight','balanced'),decision_function_shape='ovr',cache_size=float(cfg['svm'].get('cache_size_mb',4096)))
def _fidelity_svc(C,cfg): return SVC(kernel='precomputed',C=float(C),class_weight=cfg['fidelity_qsvm'].get('class_weight','balanced'),decision_function_shape='ovr',cache_size=float(cfg['fidelity_qsvm'].get('cache_size_mb',4096)))


def _auc(model,X,y):
    try:
        score=model.decision_function(X)
        if len(np.unique(y))==2:
            if np.ndim(score)>1: score=score[:,1]
            return float(roc_auc_score(y,score))
        return float(roc_auc_score(y,score,multi_class='ovr',average='macro'))
    except Exception:return np.nan

def _metrics(model,X,y):
    pred=model.predict(X)
    return {'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_precision':float(precision_score(y,pred,average='macro',zero_division=0)),'macro_recall':float(recall_score(y,pred,average='macro',zero_division=0)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'auroc':_auc(model,X,y)}


def _projection_cache(cache_dir,key): return Path(cache_dir)/f"projection_{stable_hash(key,28)}.npz"
def _project_cached(root,cache_dir,encoding,ec,Xtr,Xva,cfg,key,seed,scheme=None):
    p=_projection_cache(cache_dir,key)
    if cfg.get('cache',{}).get('enabled',True) and p.exists():
        d=np.load(p,allow_pickle=False); return d['Ztr'],d['Zva'],float(d['elapsed'])
    Ztr,_,t1=project_batch(root,encoding,Xtr,cfg,encoding_config=ec,seed=seed,measurement_scheme=scheme)
    Zva,_,t2=project_batch(root,encoding,Xva,cfg,encoding_config=ec,seed=seed+1,measurement_scheme=scheme)
    p.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(p,Ztr=Ztr,Zva=Zva,elapsed=np.array(t1+t2)); return Ztr,Zva,t1+t2


def _selection_key(row): return (-round(float(row['mean_macro_f1']),12),-round(float(row['mean_accuracy']),12),int(row.get('config_rank',0)),int(row.get('model_rank',0)))


def _inner_projected_search(root,cfg,dataset,encoding,X,y,search_idx,dimension,configs,base_seed,cache_dir,mode,repeat,fold,measurement_scheme=None):
    ys=np.asarray(y)[search_idx]; ok,msg=validate_cv(ys,int(cfg['inner_folds']))
    if not ok: raise ValueError(f'Inner CV infeasible for {dataset}/{encoding}: {msg}')
    inner_splits=_inner_cv_indices(ys,cfg,base_seed); pairs=_svc_pairs(cfg); ledger=[]; projection_time=0.0
    for config_rank,ec in enumerate(configs):
        ch=encoding_config_hash(encoding,ec); accum={k:{'f1':[],'acc':[]} for k in range(len(pairs))}
        for inner_fold,(itr_pos,iva_pos) in enumerate(inner_splits):
            itr=search_idx[np.asarray(itr_pos,int)]; iva=search_idx[np.asarray(iva_pos,int)]; seed=int((base_seed+(inner_fold+1)*3571+config_rank*10007)%(2**32-1))
            pp=FoldPreprocessor(dimension,encoding,seed); Ptr=pp.fit_transform(X[itr]); Pva=pp.transform(X[iva])
            key={'run_config_hash':config_hash(cfg),'mode':mode,'classifier':PROJECTED,'dataset':dataset,'encoding':encoding,'config_hash':ch,'repeat':repeat,'fold':fold,'inner_fold':inner_fold,'search_hash':stable_hash(search_idx.tolist(),20),'measurement':measurement_scheme or cfg['primary_measurement']}
            Ztr,Zva,elapsed=_project_cached(root,cache_dir,encoding,ec,Ptr,Pva,cfg,key,seed,measurement_scheme); projection_time+=elapsed
            for rank,(C,gamma) in enumerate(pairs):
                m=_projected_svc(C,gamma,cfg); m.fit(Ztr,y[itr]); pred=m.predict(Zva); accum[rank]['f1'].append(float(f1_score(y[iva],pred,average='macro',zero_division=0))); accum[rank]['acc'].append(float(accuracy_score(y[iva],pred)))
        for rank,(C,gamma) in enumerate(pairs):
            ledger.append({'dataset':dataset,'encoding':encoding,'classifier':PROJECTED,'mode':mode,'repeat':repeat,'fold':fold,'config_rank':config_rank,'config_hash':ch,'encoding_config_json':json.dumps(ec,sort_keys=True),'model_rank':rank,'C':C,'gamma':gamma,'mean_macro_f1':float(np.mean(accum[rank]['f1'])),'mean_accuracy':float(np.mean(accum[rank]['acc'])),'inner_folds':int(cfg['inner_folds']),'search_n':int(len(search_idx))})
    best=min(ledger,key=_selection_key)
    return dict(json.loads(best['encoding_config_json'])),float(best['C']),float(best['gamma']),float(best['mean_macro_f1']),float(best['mean_accuracy']),pd.DataFrame(ledger),float(projection_time)


def _inner_fidelity_search(root,cfg,dataset,encoding,X,y,search_idx,dimension,ec,base_seed,mode,repeat,fold):
    ys=np.asarray(y)[search_idx]; ok,msg=validate_cv(ys,int(cfg['inner_folds']))
    if not ok: raise ValueError(f'Inner fidelity CV infeasible for {dataset}/{encoding}: {msg}')
    inner_splits=_inner_cv_indices(ys,cfg,base_seed); Cs=[float(x) for x in cfg['fidelity_qsvm']['C_grid']]; accum={i:{'f1':[],'acc':[]} for i in range(len(Cs))}; ledger=[]; qtime=0.0
    for inner_fold,(itr_pos,iva_pos) in enumerate(inner_splits):
        itr=search_idx[np.asarray(itr_pos,int)]; iva=search_idx[np.asarray(iva_pos,int)]; seed=int((base_seed+(inner_fold+1)*4591)%(2**32-1)); pp=FoldPreprocessor(dimension,encoding,seed); Ptr=pp.fit_transform(X[itr]); Pva=pp.transform(X[iva])
        _,Str,t1=project_batch(root,encoding,Ptr,cfg,encoding_config=ec,seed=seed,return_states=True); _,Sva,t2=project_batch(root,encoding,Pva,cfg,encoding_config=ec,seed=seed+1,return_states=True); qtime+=t1+t2
        Ktr=fidelity_kernel(Str); Kva=fidelity_kernel(Sva,Str)
        for rank,C in enumerate(Cs):
            m=_fidelity_svc(C,cfg); m.fit(Ktr,y[itr]); pred=m.predict(Kva); accum[rank]['f1'].append(float(f1_score(y[iva],pred,average='macro',zero_division=0))); accum[rank]['acc'].append(float(accuracy_score(y[iva],pred)))
    ch=encoding_config_hash(encoding,ec)
    for rank,C in enumerate(Cs): ledger.append({'dataset':dataset,'encoding':encoding,'classifier':FIDELITY,'mode':mode,'repeat':repeat,'fold':fold,'config_hash':ch,'encoding_config_json':json.dumps(ec,sort_keys=True),'model_rank':rank,'C':C,'gamma':np.nan,'mean_macro_f1':float(np.mean(accum[rank]['f1'])),'mean_accuracy':float(np.mean(accum[rank]['acc'])),'inner_folds':int(cfg['inner_folds']),'search_n':int(len(search_idx))})
    best=min(ledger,key=_selection_key); return float(best['C']),float(best['mean_macro_f1']),float(best['mean_accuracy']),pd.DataFrame(ledger),float(qtime)


def _resource_lookup(run_paths):
    p=run_paths['metrics']/'resource_profiles_all_configs.parquet'; out={}
    if not p.exists(): return out
    df=pd.read_parquet(p); cols=['n_qubits','logical_depth','transpiled_depth','oneq_gate_count','twoq_gate_count','cx_count','twoq_depth','lnn_depth','lnn_twoq_gate_count','lnn_twoq_depth','state_preparation_cost','state_preparation_time_s']
    for _,r in df.iterrows(): out[str(r['config_hash'])]={c:(float(r[c]) if c in r and pd.notna(r[c]) else np.nan) for c in cols}
    return out


def _quantum_outfile(run_paths,mode,dataset,encoding,repeats,folds,dimension,cfg):
    d=run_paths['raw']/f'{mode}_quantum_d{dimension}'; d.mkdir(parents=True,exist_ok=True); sig=stable_hash({'h':config_hash(cfg),'mode':mode,'dataset':dataset,'encoding':encoding,'R':repeats,'K':folds,'d':dimension},16)
    return d/f'{dataset}_{_safe_label(encoding)}_R{repeats}xK{folds}_{sig}.parquet'


def _fold_complete(df,repeat,fold,classifiers):
    if df.empty:return False
    q=df[(df.status=='OK')&(df['repeat'].astype(int)==int(repeat))&(df.fold.astype(int)==int(fold))]
    return set(q.classifier.astype(str))==set(map(str,classifiers)) and len(q)==len(classifiers)


def _base_row(cfg,dataset,encoding,group,mode,dimension,repeat,fold,split_seed,tr,te,search_idx,source_idx,meta,ec,ch,resources):
    return {'run_id':cfg['run_id'],'run_config_hash':config_hash(cfg),'mode':mode,'track':f'{mode}_quantum','dataset':dataset,'benchmark_n':int(len(source_idx)),'encoding':encoding,'encoding_group':group,'dimension':int(dimension),'repeat':int(repeat),'fold':int(fold),'outer_split_seed':int(split_seed),'status':'OK','n_train':int(len(tr)),'n_test':int(len(te)),'search_n':int(len(search_idx)),'search_cap':str(cfg['optimization_search_cap'][dataset]),'search_subset_outer_train':True,'outer_test_used_for_selection':False,'inner_preprocessing_fit_scope':'inner_train_only','cohort_seed':int(cfg['cohort_seed']),'cohort_source_index_hash':stable_hash(source_idx.tolist(),20),'outer_train_index_hash':stable_hash(np.asarray(tr).tolist(),20),'outer_test_index_hash':stable_hash(np.asarray(te).tolist(),20),'search_index_hash':stable_hash(np.asarray(search_idx).tolist(),20),'n_classes':meta['n_classes'],'raw_features':meta['n_features'],'selected_encoding_config':json.dumps(ec,sort_keys=True),'encoding_config_hash':ch,'encoding_selection_classifier':cfg.get('encoding_selection_classifier',PROJECTED),**resources}


def run_quantum_condition(root,cfg,dataset,encoding,dimension,run_paths,mode='fixed',force=False,outer_repeats=None,outer_folds=None):
    root=Path(root); X,y,meta,source_idx=primary_cohort(root,dataset,cfg); reps=int(cfg['outer_repeats'] if outer_repeats is None else outer_repeats); folds=int(cfg['outer_folds'] if outer_folds is None else outer_folds); classifiers=list(cfg['quantum_classifiers'])
    outfile=_quantum_outfile(run_paths,mode,dataset,encoding,reps,folds,dimension,cfg); existing=pd.DataFrame() if force or not outfile.exists() else pd.read_parquet(outfile)
    ok,msg=validate_cv(y,folds)
    if not ok: raise ValueError(f'Outer CV infeasible for {dataset}: {msg}')
    if X.shape[1]<int(dimension): raise ValueError(f'{dataset}: raw features {X.shape[1]} < dimension {dimension}')
    q=qubit_count_for_encoding(encoding,dimension); guard=cfg.get('resource_guard',{})
    if q>int(guard.get('max_primary_qubits',8)): raise RuntimeError(f'{encoding} requires {q} qubits > max_primary_qubits')
    resources=_resource_lookup(run_paths); rows=existing.to_dict('records') if len(existing) else []; cache_dir=run_paths['cache']/mode/dataset/encoding; configs=[fixed_encoding_config(cfg,encoding)] if mode=='fixed' else encoding_configurations(cfg,encoding); group='primary' if encoding in cfg.get('primary_encodings',cfg['encodings']) else 'hybrid'
    for repeat,fold,split_seed,tr,te in iter_primary_outer_splits(X,y,cfg,dataset,reps,folds):
        if _fold_complete(pd.DataFrame(rows),repeat,fold,classifiers): continue
        rows=[r for r in rows if not (int(r.get('repeat',-1))==repeat and int(r.get('fold',-1))==fold)]
        select_seed=selection_seed(split_seed,fold); search_idx=search_subset_indices(y,tr,dataset,cfg,select_seed); assert set(search_idx).issubset(set(tr)) and set(search_idx).isdisjoint(set(te)); t0=time.perf_counter()
        ec,Cp,gp,inner_pf1,inner_pacc,ledger_p,inner_ptime=_inner_projected_search(root,cfg,dataset,encoding,X,y,search_idx,dimension,configs,select_seed,cache_dir/'inner_projected',mode,repeat,fold)
        led_dir=run_paths['raw']/'selection_ledgers'/mode/dataset/encoding; led_dir.mkdir(parents=True,exist_ok=True); atomic_parquet(ledger_p,led_dir/f'R{repeat}_F{fold}_PROJECTED.parquet')
        Cq,inner_qf1,inner_qacc,ledger_q,inner_qtime=_inner_fidelity_search(root,cfg,dataset,encoding,X,y,search_idx,dimension,ec,select_seed,mode,repeat,fold); atomic_parquet(ledger_q,led_dir/f'R{repeat}_F{fold}_FIDELITY.parquet')
        pp=FoldPreprocessor(dimension,encoding,select_seed); Ptr=pp.fit_transform(X[tr]); Pte=pp.transform(X[te]); ch=encoding_config_hash(encoding,ec); Ztr,Str,t1=project_batch(root,encoding,Ptr,cfg,encoding_config=ec,seed=select_seed+17,return_states=True); Zte,Ste,t2=project_batch(root,encoding,Pte,cfg,encoding_config=ec,seed=select_seed+18,return_states=True); rr=resources.get(ch,{})
        base=_base_row(cfg,dataset,encoding,group,mode,dimension,repeat,fold,split_seed,tr,te,search_idx,source_idx,meta,ec,ch,rr); base['projected_features']=int(Ztr.shape[1]); base['state_dimension']=int(Str.shape[1]); base['outer_quantum_time_s']=float(t1+t2)
        mp=_projected_svc(Cp,gp,cfg); mp.fit(Ztr,y[tr]); rows.append({**base,'classifier':PROJECTED,'best_C':Cp,'best_gamma':gp,'inner_macro_f1':inner_pf1,'inner_accuracy':inner_pacc,'inner_quantum_time_s':inner_ptime,'condition_time_s':float(time.perf_counter()-t0),**_metrics(mp,Zte,y[te])})
        Ktr=fidelity_kernel(Str); Kte=fidelity_kernel(Ste,Str); mq=_fidelity_svc(Cq,cfg); mq.fit(Ktr,y[tr]); rows.append({**base,'classifier':FIDELITY,'best_C':Cq,'best_gamma':np.nan,'inner_macro_f1':inner_qf1,'inner_accuracy':inner_qacc,'inner_quantum_time_s':inner_qtime,'condition_time_s':float(time.perf_counter()-t0),**_metrics(mq,Kte,y[te])})
        atomic_parquet(pd.DataFrame(rows).sort_values(['repeat','fold','classifier']).reset_index(drop=True),outfile)
    return pd.DataFrame(rows).sort_values(['repeat','fold','classifier']).reset_index(drop=True)


def run_fixed_quantum_condition(root,cfg,dataset,encoding,dimension,run_paths,force=False): return run_quantum_condition(root,cfg,dataset,encoding,dimension,run_paths,'fixed',force)
def run_optimized_quantum_condition(root,cfg,dataset,encoding,dimension,run_paths,force=False): return run_quantum_condition(root,cfg,dataset,encoding,dimension,run_paths,'optimized',force)


def _classical_grid(cfg,name): return list(ParameterGrid(cfg['classical_baseline_grids'][name]))
def _classical_model(name,params,cfg,seed):
    if name=='CLASSICAL_RBF': return SVC(kernel='rbf',C=float(params['C']),gamma=float(params['gamma']),class_weight='balanced',decision_function_shape='ovr',cache_size=float(cfg['svm'].get('cache_size_mb',4096)))
    if name=='CLASSICAL_LINEAR_SVM': return SVC(kernel='linear',C=float(params['C']),class_weight='balanced',decision_function_shape='ovr',cache_size=float(cfg['svm'].get('cache_size_mb',4096)))
    if name=='LOGISTIC_REGRESSION': return LogisticRegression(C=float(params['C']),class_weight='balanced',max_iter=3000,solver='lbfgs')
    if name=='RANDOM_FOREST': return RandomForestClassifier(n_estimators=int(params['n_estimators']),max_depth=params.get('max_depth'),min_samples_leaf=int(params.get('min_samples_leaf',1)),class_weight='balanced_subsample',random_state=int(seed),n_jobs=-1)
    raise KeyError(name)


def _inner_classical_search(cfg,name,X,y,search_idx,dimension,base_seed):
    ys=np.asarray(y)[search_idx]; ok,msg=validate_cv(ys,int(cfg['inner_folds']))
    if not ok: raise ValueError(msg)
    splits=_inner_cv_indices(ys,cfg,base_seed); rows=[]
    for rank,params in enumerate(_classical_grid(cfg,name)):
        f1s=[]; accs=[]
        for inner_fold,(itr_pos,iva_pos) in enumerate(splits):
            itr=search_idx[np.asarray(itr_pos,int)]; iva=search_idx[np.asarray(iva_pos,int)]; seed=int((base_seed+(inner_fold+1)*3571)%(2**32-1)); pp=ClassicalFoldPreprocessor(dimension,seed); Ztr=pp.fit_transform(X[itr]); Zva=pp.transform(X[iva]); m=_classical_model(name,params,cfg,seed); m.fit(Ztr,y[itr]); pred=m.predict(Zva); f1s.append(float(f1_score(y[iva],pred,average='macro',zero_division=0))); accs.append(float(accuracy_score(y[iva],pred)))
        rows.append({'model_rank':rank,'params_json':json.dumps(params,sort_keys=True),'mean_macro_f1':float(np.mean(f1s)),'mean_accuracy':float(np.mean(accs))})
    best=min(rows,key=_selection_key); return json.loads(best['params_json']),float(best['mean_macro_f1']),float(best['mean_accuracy']),pd.DataFrame(rows)


def run_classical_baseline_condition(root,cfg,dataset,baseline,dimension,run_paths,force=False):
    root=Path(root); X,y,meta,source_idx=primary_cohort(root,dataset,cfg); reps=int(cfg['outer_repeats']); folds=int(cfg['outer_folds']); d=run_paths['raw']/f'fixed_classical_d{dimension}'; d.mkdir(parents=True,exist_ok=True); sig=stable_hash({'h':config_hash(cfg),'dataset':dataset,'baseline':baseline},16); outfile=d/f'{dataset}_{baseline}_{sig}.parquet'; existing=pd.DataFrame() if force or not outfile.exists() else pd.read_parquet(outfile); rows=existing.to_dict('records') if len(existing) else []
    for repeat,fold,split_seed,tr,te in iter_primary_outer_splits(X,y,cfg,dataset):
        if any(int(r.get('repeat',-1))==repeat and int(r.get('fold',-1))==fold and r.get('status')=='OK' for r in rows): continue
        select_seed=selection_seed(split_seed,fold); search_idx=search_subset_indices(y,tr,dataset,cfg,select_seed); params,inner_f1,inner_acc,ledger=_inner_classical_search(cfg,baseline,X,y,search_idx,dimension,select_seed); ld=run_paths['raw']/'selection_ledgers'/'classical'/dataset/baseline; ld.mkdir(parents=True,exist_ok=True); atomic_parquet(ledger,ld/f'R{repeat}_F{fold}.parquet'); pp=ClassicalFoldPreprocessor(dimension,select_seed); Ztr=pp.fit_transform(X[tr]); Zte=pp.transform(X[te]); m=_classical_model(baseline,params,cfg,select_seed); m.fit(Ztr,y[tr]); rows.append({'run_id':cfg['run_id'],'run_config_hash':config_hash(cfg),'mode':'fixed','track':'classical_baseline','dataset':dataset,'benchmark_n':int(len(y)),'encoding':baseline,'encoding_group':'classical','classifier':baseline,'dimension':int(dimension),'repeat':repeat,'fold':fold,'outer_split_seed':split_seed,'status':'OK','n_train':len(tr),'n_test':len(te),'search_n':len(search_idx),'search_subset_outer_train':True,'outer_test_used_for_selection':False,'inner_preprocessing_fit_scope':'inner_train_only','cohort_seed':cfg['cohort_seed'],'cohort_source_index_hash':stable_hash(source_idx.tolist(),20),'outer_train_index_hash':stable_hash(tr.tolist(),20),'outer_test_index_hash':stable_hash(te.tolist(),20),'search_index_hash':stable_hash(search_idx.tolist(),20),'n_classes':meta['n_classes'],'raw_features':meta['n_features'],'projected_features':int(Ztr.shape[1]),'selected_encoding_config':'{}','encoding_config_hash':'CLASSICAL','best_model_params':json.dumps(params,sort_keys=True),'inner_macro_f1':inner_f1,'inner_accuracy':inner_acc,**_metrics(m,Zte,y[te])}); atomic_parquet(pd.DataFrame(rows).sort_values(['repeat','fold']),outfile)
    return pd.DataFrame(rows).sort_values(['repeat','fold']).reset_index(drop=True)


def collect_primary_results(run_paths,mode):
    if mode not in {'fixed','optimized'}: raise ValueError(mode)
    qdir=run_paths['raw']/f'{mode}_quantum_d4'; qfiles=sorted(qdir.glob('*.parquet')) if qdir.exists() else []; qdf=pd.concat([pd.read_parquet(p) for p in qfiles],ignore_index=True) if qfiles else pd.DataFrame(); qout=run_paths['metrics']/f'{mode}_quantum_results.parquet'
    if len(qdf): atomic_parquet(qdf,qout)
    if mode=='fixed':
        cdir=run_paths['raw']/'fixed_classical_d4'; cfiles=sorted(cdir.glob('*.parquet')) if cdir.exists() else []; cdf=pd.concat([pd.read_parquet(p) for p in cfiles],ignore_index=True) if cfiles else pd.DataFrame();
        if len(cdf): atomic_parquet(cdf,run_paths['metrics']/'classical_baseline_results.parquet')
        combo=pd.concat([qdf,cdf],ignore_index=True,sort=False) if len(cdf) else qdf.copy()
        if len(combo): atomic_parquet(combo,run_paths['metrics']/'fixed_primary_results.parquet')
        return combo
    return qdf
