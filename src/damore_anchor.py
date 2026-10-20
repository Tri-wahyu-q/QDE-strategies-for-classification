from __future__ import annotations
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV,ParameterGrid,StratifiedKFold,cross_validate
from sklearn.svm import SVC


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def run_damore_projected_anchor(root,cfg,run_paths,force=False):
    root=Path(root); ac=cfg['damore_anchor']; out_json=run_paths['metrics']/'damore_replication_anchor.json'; out_folds=run_paths['metrics']/'damore_replication_anchor_folds.csv'; out_grid=run_paths['metrics']/'damore_replication_anchor_grid.csv'
    if out_json.exists() and not force: return json.loads(out_json.read_text())
    path=root/ac['reference_projected_csv']; df=pd.read_csv(path).sample(frac=1,random_state=int(ac.get('seed',123)))
    if 'label' not in df.columns: raise ValueError("D'Amore projected reference must contain label column")
    X=df.drop(columns=['label']).to_numpy(float); y=df['label'].to_numpy(); params={'C':ac['C_grid'],'gamma':ac['gamma_grid'],'kernel':['rbf']}
    t0=time.time(); grid=GridSearchCV(SVC(),params,verbose=1,cv=int(ac['nfolds']),n_jobs=int(ac.get('n_jobs',1)),scoring=str(ac.get('scoring','f1')),refit=True,error_score='raise'); grid.fit(X,y); elapsed=time.time()-t0
    bi=int(grid.best_index_); res=grid.cv_results_; f1_folds=np.array([res[f'split{i}_test_score'][bi] for i in range(int(ac['nfolds']))],float)
    cv=StratifiedKFold(n_splits=int(ac['nfolds']),shuffle=False); best=SVC(**grid.best_params_); extra=cross_validate(best,X,y,cv=cv,scoring={'f1':'f1','accuracy':'accuracy'},n_jobs=int(ac.get('n_jobs',1)),return_train_score=False)
    pd.DataFrame({'fold':np.arange(1,int(ac['nfolds'])+1),'f1_source_grid':f1_folds,'f1_refit_same_params':extra['test_f1'],'accuracy_same_f1_selected_params':extra['test_accuracy']}).to_csv(out_folds,index=False); pd.DataFrame(res).to_csv(out_grid,index=False)
    mean=float(grid.best_score_); std=float(res['std_test_score'][bi]); half=float(2*std/np.sqrt(int(ac['nfolds']))); exact_tol=float(ac.get('exact_tolerance_f1',1e-12))
    exact_ok=bool(len(ParameterGrid(params))==int(ac['expected_candidates']) and len(X)==int(ac['expected_n_samples']) and X.shape[1]==int(ac['expected_n_features']) and float(grid.best_params_['C'])==float(ac['expected_best_C']) and float(grid.best_params_['gamma'])==float(ac['expected_best_gamma']) and abs(mean-float(ac['expected_f1_mean']))<=exact_tol)
    summary={'reference_file':str(path.relative_to(root)),'reference_sha256':sha256(path),'shape_dataset':[int(df.shape[0]),int(df.shape[1])],'training_shape':[int(X.shape[0]),int(X.shape[1])],'n_candidates':len(ParameterGrid(params)),'nfolds':int(ac['nfolds']),'scoring':ac['scoring'],'best_params':grid.best_params_,'f1_mean':mean,'f1_std':std,'f1_ci95_source_rule':[mean-half,mean+half],'accuracy_mean_same_f1_selected_params':float(extra['test_accuracy'].mean()),'accuracy_std_same_f1_selected_params':float(extra['test_accuracy'].std(ddof=0)),'n_support_total':int(grid.best_estimator_.n_support_.sum()),'n_support_by_class':[int(x) for x in grid.best_estimator_.n_support_],'elapsed_s':elapsed,'expected_f1_mean':float(ac['expected_f1_mean']),'delta_vs_expected_f1':mean-float(ac['expected_f1_mean']),'expected_best_C':float(ac['expected_best_C']),'expected_best_gamma':float(ac['expected_best_gamma']),'exact_tolerance_f1':exact_tol,'damore_anchor_ok':exact_ok}
    out_json.write_text(json.dumps(summary,indent=2)); return summary
