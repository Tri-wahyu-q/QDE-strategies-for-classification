from __future__ import annotations
from pathlib import Path
import hashlib
import importlib
import inspect
import sys
import numpy as np

_CACHE={}


def _call_with_supported(fn,n_features:int,**requested):
    sig=inspect.signature(fn); kwargs={}
    if 'n_wire' in sig.parameters: kwargs['n_wire']=int(n_features)
    elif 'n_features' in sig.parameters: kwargs['n_features']=int(n_features)
    else: raise TypeError(f'Unsupported D\'Amore builder signature: {sig}')
    for k,v in requested.items():
        if k in sig.parameters: kwargs[k]=v
    return fn(**kwargs)


def load_damore_circuits(root: str|Path,refresh: bool=False):
    repo=Path(root)/'vendor/QK'; key=str(repo.resolve())
    if key in _CACHE and not refresh: return _CACHE[key]
    circuits_file=repo/'pqk/Circuits.py'
    if not circuits_file.exists(): raise FileNotFoundError(circuits_file)
    repo_s=str(repo.resolve())
    if repo_s not in sys.path: sys.path.insert(0,repo_s)
    importlib.invalidate_caches()
    if refresh:
        for m in ['pqk.Circuits','pqk']:
            sys.modules.pop(m,None)
    module=importlib.import_module('pqk.Circuits'); _CACHE[key]=(module,module.Circuits)
    return _CACHE[key]


def source_audit(root: str|Path) -> list[dict]:
    _,C=load_damore_circuits(root); rows=[]
    for attr in ['IQP_HuangE2','Trotter_HuangE3','x_encoded','xyz_encoded']:
        fn=getattr(C,attr); src=inspect.getsource(fn)
        rows.append({'function':f'Circuits.{attr}','signature':str(inspect.signature(fn)),'sha256':hashlib.sha256(src.encode()).hexdigest()})
    return rows


def build_iqp(root: str|Path,n_features:int):
    _,C=load_damore_circuits(root)
    return _call_with_supported(C.IQP_HuangE2,n_features,full_ent=False)


def build_trotter(root: str|Path,n_features:int,T:int=20,initialization_seed:int=20260821):
    module,C=load_damore_circuits(root); fn=C.Trotter_HuangE3; original=getattr(module,'random_statevector')
    rng=np.random.default_rng(int(initialization_seed))
    def deterministic_rsv(dims,*args,**kwargs):
        local=int(rng.integers(0,np.iinfo(np.uint32).max,dtype=np.uint32))
        try: return original(dims,seed=local)
        except TypeError: return original(dims,local)
    module.random_statevector=deterministic_rsv
    try: return _call_with_supported(fn,n_features,full_ent=False,T=int(T))
    finally: module.random_statevector=original
