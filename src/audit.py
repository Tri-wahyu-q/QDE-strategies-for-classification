from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .utils import config_hash,stable_hash,write_json
from .datasets import primary_cohort,search_subset_indices
from .benchmark import iter_primary_outer_splits,selection_seed
from .encodings import all_quantum_encodings,encoding_configurations,encoding_config_hash
from .quantum_projection import unique_undirected_edges


def _coverage(df,expected_pairs,datasets,repeats,folds):
    q=df[df.status.eq('OK')].copy(); expected_each=int(repeats)*int(folds); groups=q.groupby(['dataset','encoding','classifier']).size(); keys={(d,e,c) for d in datasets for e,c in expected_pairs}; expected_total=len(keys)*expected_each
    return bool(len(q)==expected_total and set(groups.index)==keys and (groups==expected_each).all()),int(expected_total),int(len(q))

def _no_duplicates(df):
    q=df[df.status.eq('OK')]; keys=['dataset','encoding','classifier','repeat','fold']; return bool(not q.duplicated(keys).any())

def _config_hash_ok(df,cfg):
    q=df[df.status.eq('OK')]; return bool(len(q)>0 and 'run_config_hash' in q.columns and q.run_config_hash.eq(config_hash(cfg)).all())

def _leakage_audit(root,cfg,*dfs):
    expected={}
    for ds in cfg['datasets']:
        X,y,_,source_idx=primary_cohort(root,ds,cfg); cohort_hash=stable_hash(source_idx.tolist(),20)
        for repeat,fold,split_seed,tr,te in iter_primary_outer_splits(X,y,cfg,ds):
            seed=selection_seed(split_seed,fold); search=search_subset_indices(y,tr,ds,cfg,seed)
            if not set(search).issubset(set(tr)) or not set(search).isdisjoint(set(te)):return False
            expected[(ds,repeat,fold)]={'cohort_source_index_hash':cohort_hash,'outer_train_index_hash':stable_hash(tr.tolist(),20),'outer_test_index_hash':stable_hash(te.tolist(),20),'search_index_hash':stable_hash(search.tolist(),20)}
    for df in dfs:
        for _,r in df[df.status.eq('OK')].iterrows():
            e=expected.get((r.dataset,int(r['repeat']),int(r['fold'])))
            if e is None:return False
            for k,v in e.items():
                if str(r.get(k,''))!=str(v):return False
            if not bool(r.get('search_subset_outer_train',False)):return False
            if bool(r.get('outer_test_used_for_selection',True)):return False
            if str(r.get('inner_preprocessing_fit_scope',''))!='inner_train_only':return False
    return True

def _unique_zz_ok(max_qubits=8):
    for n in range(2,int(max_qubits)+1):
        for top in ['linear','ring','all']:
            edges=unique_undirected_edges(n,top); norm=[tuple(sorted(e)) for e in edges]
            if len(norm)!=len(set(norm)) or any(a==b for a,b in norm):return False
    return True

def run_final_audit(root,cfg,run_paths):
    root=Path(root); fixed=pd.read_parquet(run_paths['metrics']/'fixed_quantum_results.parquet'); optimized=pd.read_parquet(run_paths['metrics']/'optimized_quantum_results.parquet'); classical=pd.read_parquet(run_paths['metrics']/'classical_baseline_results.parquet'); resources=pd.read_parquet(run_paths['metrics']/'resource_profiles_all_configs.parquet'); qenc=all_quantum_encodings(cfg); qpair=[(e,c) for e in qenc for c in cfg['quantum_classifiers']]; cpair=[(b,b) for b in cfg['classical_baselines']]
    f_ok,f_exp,f_act=_coverage(fixed,qpair,cfg['datasets'],cfg['outer_repeats'],cfg['outer_folds']); o_ok,o_exp,o_act=_coverage(optimized,qpair,cfg['datasets'],cfg['outer_repeats'],cfg['outer_folds']); c_ok,c_exp,c_act=_coverage(classical,cpair,cfg['datasets'],cfg['outer_repeats'],cfg['outer_folds']); primary=fixed[fixed.encoding_group.eq('primary')]; p_ok,p_exp,p_act=_coverage(primary,[(e,c) for e in cfg['primary_encodings'] for c in cfg['quantum_classifiers']],cfg['datasets'],cfg['outer_repeats'],cfg['outer_folds'])
    expected_hashes={encoding_config_hash(enc,ec) for enc in qenc for ec in encoding_configurations(cfg,enc)}; present=set(resources.config_hash.astype(str)); required=['n_qubits','transpiled_depth','twoq_gate_count','state_preparation_cost']; resource_ok=bool(expected_hashes.issubset(present) and all(c in resources.columns and resources[c].notna().all() for c in required))
    anchor_p=run_paths['metrics']/'damore_replication_anchor.json'; anchor=json.loads(anchor_p.read_text()) if anchor_p.exists() else {}; ac=cfg['damore_anchor']; damore_ok=bool(anchor and anchor.get('damore_anchor_ok',False) and anchor.get('n_candidates')==int(ac['expected_candidates']))
    selector_p=run_paths['metrics']/'auto_selector_results.parquet'; selector=pd.read_parquet(selector_p) if selector_p.exists() else pd.DataFrame(); selector_ok=bool(len(selector)>0 and selector.target_excluded_from_meta_training.fillna(False).all() and selector.groupby(['mode','classifier','scope','dataset']).size().ge(int(cfg['outer_repeats'])*int(cfg['outer_folds'])).all())
    flags={'fixed_quantum_coverage_ok':f_ok,'optimized_quantum_coverage_ok':o_ok,'classical_coverage_ok':c_ok,'primary10_coverage_ok':p_ok,'unique_quantum_keys_ok':bool(_no_duplicates(fixed) and _no_duplicates(optimized) and _no_duplicates(classical)),'unique_zz_observables_ok':_unique_zz_ok(cfg.get('resource_guard',{}).get('max_primary_qubits',8)),'damore_anchor_ok':damore_ok,'resource_coverage_ok':resource_ok,'no_outer_test_leakage':_leakage_audit(root,cfg,fixed,optimized,classical),'config_hash_ok':bool(_config_hash_ok(fixed,cfg) and _config_hash_ok(optimized,cfg) and _config_hash_ok(classical,cfg)),'auto_selector_lodo_ok':selector_ok}
    report={'run_id':cfg['run_id'],'config_hash':config_hash(cfg),'counts':{'fixed_quantum_expected':f_exp,'fixed_quantum_actual':f_act,'optimized_quantum_expected':o_exp,'optimized_quantum_actual':o_act,'classical_expected':c_exp,'classical_actual':c_act,'primary10_fixed_expected':p_exp,'primary10_fixed_actual':p_act},'flags':flags,'all_success_criteria_ok':bool(all(flags.get(k,False) for k in cfg['success_criteria']['required_flags']))}; write_json(run_paths['metadata']/'final_success_criteria.json',report); return report
