from __future__ import annotations
from pathlib import Path
import math, time
import numpy as np
from .encodings import build_bound_circuit


def statevector_from_row(root,encoding,xrow,cfg,encoding_config=None):
    from qiskit.quantum_info import Statevector
    qc=build_bound_circuit(root,encoding,np.asarray(xrow,float),cfg,encoding_config)
    return Statevector.from_instruction(qc).data


def _sign_matrix(n_qubits):
    states=np.arange(2**n_qubits,dtype=np.uint64); out=np.empty((n_qubits,len(states)),float)
    for q in range(n_qubits): out[q]=1.0-2.0*((states>>q)&1).astype(np.int8)
    return out


def unique_undirected_edges(n_qubits, topology='ring'):
    n=int(n_qubits)
    if n<2:return []
    top=str(topology).lower()
    if top in {'all','full','complete'}:
        return [(i,j) for i in range(n) for j in range(i+1,n)]
    if top in {'linear','line'}:
        return [(i,i+1) for i in range(n-1)]
    if top=='ring':
        edges={(min(i,(i+1)%n),max(i,(i+1)%n)) for i in range(n)}
        return sorted(edges)
    raise ValueError(f'Unknown ZZ topology {topology}')


def observable_spec(n_qubits,scheme):
    s=str(scheme).lower()
    if s in {'z','z_only'}: return {'z':list(range(n_qubits)),'zz':[]}
    if s in {'z_zz','zz','both','z_zz_unique_ring'}: return {'z':list(range(n_qubits)),'zz':unique_undirected_edges(n_qubits,'ring')}
    if s in {'z_zz_unique_linear'}: return {'z':list(range(n_qubits)),'zz':unique_undirected_edges(n_qubits,'linear')}
    if s in {'z_zz_unique_all','z_zz_all'}: return {'z':list(range(n_qubits)),'zz':unique_undirected_edges(n_qubits,'all')}
    raise ValueError(f'Unknown measurement scheme {scheme}')


def project_statevector(state,scheme='z_zz_unique_ring',shots=None,rng=None):
    state=np.asarray(state,complex); n=int(round(math.log2(len(state)))); p=(np.abs(state)**2).real; p=p/p.sum(); signs=_sign_matrix(n); spec=observable_spec(n,scheme)
    if shots is not None:
        rng=np.random.default_rng() if rng is None else rng; draws=rng.choice(len(p),size=int(shots),p=p,replace=True); sm=signs[:,draws]
        z=[float(sm[q].mean()) for q in spec['z']]; zz=[float((sm[a]*sm[b]).mean()) for a,b in spec['zz']]
    else:
        z=[float(np.dot(signs[q],p)) for q in spec['z']]; zz=[float(np.dot(signs[a]*signs[b],p)) for a,b in spec['zz']]
    return np.asarray(z+zz,float)


def project_batch(root,encoding,X,cfg,*,encoding_config=None,shots=None,seed=42,return_states=False,measurement_scheme=None):
    X=np.asarray(X,float); rng=np.random.default_rng(int(seed)); Z=[]; states=[]; t0=time.perf_counter(); scheme=measurement_scheme or cfg.get('primary_measurement','z_zz_unique_ring')
    for row in X:
        sv=statevector_from_row(root,encoding,row,cfg,encoding_config); Z.append(project_statevector(sv,scheme,shots=shots,rng=rng))
        if return_states: states.append(sv)
    elapsed=time.perf_counter()-t0
    return np.asarray(Z,float),(np.asarray(states,complex) if return_states else None),elapsed
