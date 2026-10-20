from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def preprocessing_family(encoding: str) -> str:
    e=str(encoding).lower()
    if e=='basis' or e.startswith('basis_'): return 'basis'
    if e=='amplitude': return 'amplitude'
    return 'angle'


class FoldPreprocessor:
    """Outer/inner-fold-safe preprocessing. Fit only on the training side of the active fold."""
    def __init__(self, dimension:int, encoding:str, seed:int=42):
        self.dimension=int(dimension); self.encoding=str(encoding); self.seed=int(seed)
        self.standard=StandardScaler(); self.pca=None; self.angle_scaler=MinMaxScaler((0.0,np.pi))
        self.basis_thresholds=None; self.fitted_=False

    def fit(self,X):
        X=np.asarray(X,float)
        if X.shape[1] < self.dimension: raise ValueError(f'raw features={X.shape[1]} < target dimension={self.dimension}')
        z=self.standard.fit_transform(X)
        if X.shape[1] > self.dimension:
            self.pca=PCA(n_components=self.dimension,random_state=self.seed); z=self.pca.fit_transform(z)
        fam=preprocessing_family(self.encoding)
        if fam=='basis': self.basis_thresholds=np.median(z,axis=0)
        elif fam=='angle': self.angle_scaler.fit(z)
        self.fitted_=True; return self

    def _common(self,X):
        if not self.fitted_: raise RuntimeError('preprocessor not fitted')
        z=self.standard.transform(np.asarray(X,float))
        return self.pca.transform(z) if self.pca is not None else z

    def transform(self,X):
        z=self._common(X); fam=preprocessing_family(self.encoding)
        if fam=='basis': return (z>self.basis_thresholds).astype(float)
        if fam=='amplitude':
            norm=np.linalg.norm(z,axis=1,keepdims=True); out=z.copy(); zero=(norm[:,0]<1e-12); norm[zero]=1.0; out=out/norm
            if np.any(zero): out[zero]=0.0; out[zero,0]=1.0
            return out
        return np.clip(self.angle_scaler.transform(z),0.0,np.pi)

    def fit_transform(self,X): return self.fit(X).transform(X)
    def metadata(self):
        return {'dimension':self.dimension,'encoding':self.encoding,'family':preprocessing_family(self.encoding),'pca_used':self.pca is not None,'pca_explained_variance':None if self.pca is None else float(self.pca.explained_variance_ratio_.sum())}


class ClassicalFoldPreprocessor:
    def __init__(self,dimension:int,seed:int=42):
        self.dimension=int(dimension); self.seed=int(seed); self.standard=StandardScaler(); self.pca=None; self.fitted_=False
    def fit(self,X):
        X=np.asarray(X,float)
        if X.shape[1] < self.dimension: raise ValueError('insufficient raw features')
        z=self.standard.fit_transform(X)
        if X.shape[1] > self.dimension:
            self.pca=PCA(n_components=self.dimension,random_state=self.seed); self.pca.fit(z)
        self.fitted_=True; return self
    def transform(self,X):
        z=self.standard.transform(np.asarray(X,float)); return self.pca.transform(z) if self.pca is not None else z
    def fit_transform(self,X): return self.fit(X).transform(X)
