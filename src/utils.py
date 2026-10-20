from __future__ import annotations
from pathlib import Path
import hashlib, json, os, shutil, tempfile
import pandas as pd
import yaml


def _jsonable(x):
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k): _jsonable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [_jsonable(v) for v in x]
    if hasattr(x, 'item'):
        try: return x.item()
        except Exception: pass
    return x


def stable_hash(obj, n=20):
    payload=json.dumps(_jsonable(obj),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()[:int(n)]


def config_hash(cfg): return stable_hash(cfg,20)


def load_config(root):
    root=Path(root)
    with open(root/'config/experiment_config.yaml','r',encoding='utf-8') as f: return yaml.safe_load(f)


def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(_jsonable(obj),indent=2,sort_keys=True),encoding='utf-8')
    tmp.replace(path)


def atomic_parquet(df,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    df.to_parquet(tmp,index=False)
    tmp.replace(path)


def make_run_paths(root,cfg):
    root=Path(root); base=root/'runs'/str(cfg['run_id'])
    out={'base':base}
    for k in ['raw','metrics','figures','tables','metadata','cache']:
        out[k]=base/k; out[k].mkdir(parents=True,exist_ok=True)
    return out


def copy_missing_tree(src,dst):
    src=Path(src); dst=Path(dst); copied=[]
    if not src.exists(): return copied
    for p in src.rglob('*'):
        if p.is_dir(): continue
        rel=p.relative_to(src); q=dst/rel
        if not q.exists():
            q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q); copied.append(str(rel))
    return copied


def bootstrap_from_v5(root,cfg):
    """Copy only missing immutable assets from V5OPT into V6; never writes to V5OPT."""
    root=Path(root); legacy=Path(cfg.get('legacy_v5_root',''))
    report={'legacy_root':str(legacy),'legacy_exists':legacy.exists(),'copied':{}}
    if not legacy.exists(): return report
    for rel in ['data/raw','reference/damore','vendor/QK']:
        report['copied'][rel]=copy_missing_tree(legacy/rel,root/rel)
    return report


def sha256_file(path, chunk=1<<20):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(chunk),b''): h.update(b)
    return h.hexdigest()
