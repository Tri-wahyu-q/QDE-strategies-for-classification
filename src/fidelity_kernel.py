from __future__ import annotations
import numpy as np


def fidelity_kernel(states_a,states_b=None,dtype=np.float64):
    A=np.asarray(states_a,complex); B=A if states_b is None else np.asarray(states_b,complex)
    K=np.abs(A @ B.conj().T)**2
    return np.asarray(np.clip(K.real,0.0,1.0),dtype=dtype)


def kernel_sanity(K, symmetric=True, tol=1e-8):
    K=np.asarray(K,float); out={'finite':bool(np.isfinite(K).all()),'min':float(np.nanmin(K)),'max':float(np.nanmax(K))}
    if symmetric:
        out['symmetric']=bool(np.allclose(K,K.T,atol=tol,rtol=0)); out['diag_one']=bool(np.allclose(np.diag(K),1.0,atol=1e-6,rtol=0))
        ev=np.linalg.eigvalsh((K+K.T)/2); out['min_eigenvalue']=float(ev.min()); out['psd_with_tolerance']=bool(ev.min()>=-1e-7)
    return out
