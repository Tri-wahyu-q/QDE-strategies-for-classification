from __future__ import annotations
from pathlib import Path
import gzip
import io
import struct
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

DATASET_ORDER = [
    'Iris','Wine','WDBC','Banknote','Diabetes','Occupancy','COGITO','MNIST','FashionMNIST'
]

_PUBLIC_URLS = {
    'iris.data': 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
    'wine.data': 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data',
    'wdbc.data': 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data',
    'data_banknote_authentication.txt': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt',
    'pima-indians-diabetes.data.csv': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv',
    'occupancy_data.zip': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip',
    'mnist-train-images-idx3-ubyte.gz': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz',
    'mnist-train-labels-idx1-ubyte.gz': 'https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz',
    'fashion-train-images-idx3-ubyte.gz': 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz',
    'fashion-train-labels-idx1-ubyte.gz': 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz',
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_public_data(root: str | Path, names=DATASET_ORDER) -> list[str]:
    """Download only missing public files required by the requested datasets.

    COGITO uses the pinned D'Amore reference CSV shipped with this package.
    The function is idempotent and never overwrites an existing local file.
    """
    root = Path(root)
    raw = root / 'data' / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    needed = set()
    for name in names:
        if name == 'Iris': needed.add('iris.data')
        elif name == 'Wine': needed.add('wine.data')
        elif name == 'WDBC': needed.add('wdbc.data')
        elif name == 'Banknote': needed.add('data_banknote_authentication.txt')
        elif name == 'Diabetes' and not (raw / 'diabetes.csv').exists(): needed.add('pima-indians-diabetes.data.csv')
        elif name == 'Occupancy':
            occ = ['datatraining.txt','datatest.txt','datatest2.txt']
            if not all((raw / x).exists() for x in occ): needed.add('occupancy_data.zip')
        elif name == 'MNIST':
            needed |= {'mnist-train-images-idx3-ubyte.gz','mnist-train-labels-idx1-ubyte.gz'}
        elif name == 'FashionMNIST':
            needed |= {'fashion-train-images-idx3-ubyte.gz','fashion-train-labels-idx1-ubyte.gz'}
    downloaded=[]
    for fn in sorted(needed):
        target=raw/fn
        if not target.exists():
            _download(_PUBLIC_URLS[fn], target); downloaded.append(fn)
        if fn == 'occupancy_data.zip':
            with zipfile.ZipFile(target) as zf:
                for member in zf.namelist():
                    base=Path(member).name
                    if base in {'datatraining.txt','datatest.txt','datatest2.txt'}:
                        out=raw/base
                        if not out.exists():
                            with zf.open(member) as src, open(out,'wb') as dst: dst.write(src.read())
    return downloaded


def _idx_images(path: Path) -> np.ndarray:
    with gzip.open(path,'rb') as f:
        magic, n, rows, cols = struct.unpack('>IIII', f.read(16))
        if magic != 2051: raise ValueError(f'Bad IDX image magic {magic}: {path}')
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows*cols)
    return arr.astype(np.float32)/255.0


def _idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path,'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        if magic != 2049: raise ValueError(f'Bad IDX label magic {magic}: {path}')
        y = np.frombuffer(f.read(), dtype=np.uint8)
    if len(y) != n: raise ValueError('IDX label length mismatch')
    return y.astype(int)


def _occupancy(root: Path) -> tuple[np.ndarray,np.ndarray]:
    raw=root/'data/raw'
    paths=[raw/'datatraining.txt',raw/'datatest.txt',raw/'datatest2.txt']
    frames=[pd.read_csv(p) for p in paths]
    df=pd.concat(frames,ignore_index=True)
    target='Occupancy'
    feature_cols=['Temperature','Humidity','Light','CO2','HumidityRatio']
    missing=[c for c in [*feature_cols,target] if c not in df.columns]
    if missing: raise ValueError(f'Occupancy missing columns: {missing}')
    clean=df[feature_cols+[target]].apply(pd.to_numeric,errors='coerce').dropna()
    return clean[feature_cols].to_numpy(float), clean[target].to_numpy()


def load_dataset(root: str | Path, name: str, auto_download: bool = True) -> tuple[np.ndarray,np.ndarray,dict]:
    root=Path(root); raw=root/'data/raw'; name=str(name)
    if auto_download:
        try: ensure_public_data(root,[name])
        except Exception as e:
            # Raise a clearer error below if the required file is still missing.
            download_error=e
        else: download_error=None
    else: download_error=None

    def need(path: Path):
        if not path.exists():
            suffix=f' Auto-download error: {download_error}' if download_error else ''
            raise FileNotFoundError(f'Missing required dataset file: {path}.{suffix}')
        return path

    if name=='Iris':
        df=pd.read_csv(need(raw/'iris.data'),header=None).dropna(); X=df.iloc[:,:4].to_numpy(float); y=df.iloc[:,4].astype(str).to_numpy(); domain='tabular'; task='multiclass'
    elif name=='Wine':
        df=pd.read_csv(need(raw/'wine.data'),header=None).dropna(); y=df.iloc[:,0].to_numpy(); X=df.iloc[:,1:].to_numpy(float); domain='tabular'; task='multiclass'
    elif name=='WDBC':
        df=pd.read_csv(need(raw/'wdbc.data'),header=None).dropna(); y=df.iloc[:,1].astype(str).to_numpy(); X=df.iloc[:,2:].to_numpy(float); domain='medical'; task='binary'
    elif name=='Banknote':
        df=pd.read_csv(need(raw/'data_banknote_authentication.txt'),header=None).dropna(); X=df.iloc[:,:4].to_numpy(float); y=df.iloc[:,4].to_numpy(); domain='tabular'; task='binary'
    elif name=='Diabetes':
        if (raw/'diabetes.csv').exists():
            df=pd.read_csv(raw/'diabetes.csv').dropna(); X=df.iloc[:,:-1].to_numpy(float); y=df.iloc[:,-1].to_numpy()
        else:
            cols=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
            df=pd.read_csv(need(raw/'pima-indians-diabetes.data.csv'),header=None,names=cols).dropna(); X=df.iloc[:,:-1].to_numpy(float); y=df['Outcome'].to_numpy()
        domain='medical'; task='binary'
    elif name=='Occupancy':
        X,y=_occupancy(root); domain='sensor'; task='binary'
    elif name=='COGITO':
        p=raw/'cogito_env.sel3.csv'
        if not p.exists(): p=root/'reference/damore/env.sel3.sk_sc.csv'
        df=pd.read_csv(need(p)).dropna()
        target='occupancy' if 'occupancy' in df.columns else 'label'
        y=df[target].to_numpy(); X=df.drop(columns=[target]).to_numpy(float); domain='iot'; task='binary'
    elif name=='MNIST':
        X=_idx_images(need(raw/'mnist-train-images-idx3-ubyte.gz')); y=_idx_labels(need(raw/'mnist-train-labels-idx1-ubyte.gz')); domain='image'; task='multiclass'
    elif name=='FashionMNIST':
        X=_idx_images(need(raw/'fashion-train-images-idx3-ubyte.gz')); y=_idx_labels(need(raw/'fashion-train-labels-idx1-ubyte.gz')); domain='image'; task='multiclass'
    else: raise KeyError(name)

    X=np.asarray(X,dtype=np.float32); y=np.asarray(y)
    good=np.isfinite(X).all(axis=1); X=X[good]; y=y[good]
    le=LabelEncoder(); y_enc=le.fit_transform(y)
    meta={'dataset':name,'domain':domain,'task':task,'n_samples':int(len(y_enc)),'n_features':int(X.shape[1]),'n_classes':int(len(le.classes_)),'classes':[str(x) for x in le.classes_],'class_counts':{str(int(i)):int((y_enc==i).sum()) for i in np.unique(y_enc)}}
    return X,y_enc.astype(int),meta


def _stratified_downsample(indices: np.ndarray,y: np.ndarray,n: int,seed: int) -> np.ndarray:
    indices=np.asarray(indices,dtype=int); y=np.asarray(y); ysub=y[indices]
    if n>=len(indices): return np.sort(indices.copy())
    sss=StratifiedShuffleSplit(n_splits=1,train_size=int(n),random_state=int(seed))
    pos,_=next(sss.split(np.zeros((len(indices),1)),ysub))
    return np.sort(indices[pos])


def _equal_per_class_indices(y: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    y=np.asarray(y); rng=np.random.default_rng(int(seed)); out=[]
    for cls in np.sort(np.unique(y)):
        idx=np.flatnonzero(y==cls)
        if len(idx)<int(per_class): raise ValueError(f'class {cls} has {len(idx)} < requested {per_class}')
        out.extend(rng.choice(idx,size=int(per_class),replace=False).tolist())
    return np.sort(np.asarray(out,dtype=int))


def primary_cohort_indices(y: np.ndarray,name: str,cfg: dict) -> np.ndarray:
    spec=cfg['primary_cohorts'][str(name)]; mode=str(spec['mode']).lower(); seed=int(cfg['cohort_seed'])
    all_idx=np.arange(len(y),dtype=int)
    if mode=='full': idx=all_idx
    elif mode=='stratified_n': idx=_stratified_downsample(all_idx,y,int(spec['n']),seed)
    elif mode=='equal_per_class': idx=_equal_per_class_indices(y,int(spec['per_class']),seed)
    else: raise ValueError(f'Unknown cohort mode {mode} for {name}')
    expected=spec.get('expected_n')
    if expected is not None and len(idx)!=int(expected): raise AssertionError(f'{name}: expected cohort N={expected}, got {len(idx)}')
    if name=='Occupancy' and spec.get('expected_available_n') is not None and len(y)!=int(spec['expected_available_n']):
        raise AssertionError(f'Occupancy: expected merged available N={spec["expected_available_n"]}, got {len(y)}')
    if mode=='equal_per_class':
        counts=np.unique(np.asarray(y)[idx],return_counts=True)[1]
        if not np.all(counts==int(spec['per_class'])): raise AssertionError(f'{name}: equal-per-class cohort violated: {counts.tolist()}')
    return idx


def primary_cohort(root: str|Path,name: str,cfg: dict):
    X,y,meta=load_dataset(root,name,auto_download=bool(cfg.get('auto_download_public_data',True)))
    idx=primary_cohort_indices(y,name,cfg)
    m=dict(meta); m['available_n']=int(len(y)); m['benchmark_n']=int(len(idx)); m['cohort_mode']=cfg['primary_cohorts'][name]['mode']; m['cohort_seed']=int(cfg['cohort_seed']); vals,counts=np.unique(y[idx],return_counts=True); m['class_counts']={str(int(v)):int(c) for v,c in zip(vals,counts)}
    return X[idx],y[idx],m,idx


def dataset_registry(root: str|Path,cfg: dict) -> pd.DataFrame:
    rows=[]
    for name in cfg['datasets']:
        X,y,m=load_dataset(root,name,auto_download=bool(cfg.get('auto_download_public_data',True))); idx=primary_cohort_indices(y,name,cfg)
        vals,counts=np.unique(y[idx],return_counts=True)
        rows.append({**m,'available_n':len(y),'benchmark_n':len(idx),'cohort_mode':cfg['primary_cohorts'][name]['mode'],'cohort_seed':int(cfg['cohort_seed']),'cohort_class_counts':{str(int(v)):int(c) for v,c in zip(vals,counts)}})
    return pd.DataFrame(rows)


def nested_budget_indices(y: np.ndarray,budgets=(100,150,200),seed: int=42) -> dict[int,np.ndarray|None]:
    y=np.asarray(y); out={}; current=np.arange(len(y),dtype=int)
    for k,b in enumerate(sorted(set(map(int,budgets)),reverse=True)):
        if b>len(y): out[b]=None; continue
        current=_stratified_downsample(current,y,b,int(seed)+101*k); out[b]=current.copy()
    return {b:out.get(b) for b in sorted(set(map(int,budgets)))}


def validate_cv(y_subset: np.ndarray,n_splits: int) -> tuple[bool,str]:
    counts=np.unique(np.asarray(y_subset),return_counts=True)[1]
    if counts.min()<int(n_splits): return False,f'min class count {counts.min()} < n_splits={n_splits}'
    return True,'OK'


def search_subset_indices(y: np.ndarray,outer_train_idx: np.ndarray,dataset: str,cfg: dict,seed: int) -> np.ndarray:
    """Return deterministic configuration-search members using outer training only."""
    tr=np.asarray(outer_train_idx,dtype=int); cap=cfg['optimization_search_cap'][dataset]
    if isinstance(cap,str) and cap.lower()=='full': return np.sort(tr.copy())
    return _stratified_downsample(tr,np.asarray(y),min(int(cap),len(tr)),int(seed))
