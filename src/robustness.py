from __future__ import annotations
from pathlib import Path
import numpy as np
from .encodings import build_bound_circuit
from .quantum_projection import project_statevector,observable_spec

NOISE_PRESETS={'noiseless':{'p1':0.0,'p2':0.0},'low':{'p1':0.0005,'p2':0.005},'moderate':{'p1':0.002,'p2':0.02}}
_AER_BASIS=['rz','sx','x','cx']

def shot_project_batch(root,encoding,X,cfg,shots,seed=42,encoding_config=None,measurement_scheme=None):
    from qiskit.quantum_info import Statevector
    rng=np.random.default_rng(int(seed)); scheme=measurement_scheme or cfg.get('primary_measurement','z_zz_unique_ring'); Z=[]
    for row in np.asarray(X):
        sv=Statevector.from_instruction(build_bound_circuit(root,encoding,row,cfg,encoding_config)).data; Z.append(project_statevector(sv,scheme,shots=int(shots),rng=rng))
    return np.asarray(Z,float)

def _noise_model(level):
    from qiskit_aer.noise import NoiseModel,depolarizing_error
    pars=NOISE_PRESETS[level]; nm=NoiseModel()
    if pars['p1']>0:
        e1=depolarizing_error(pars['p1'],1)
        for g in ['rz','sx','x']:nm.add_all_qubit_quantum_error(e1,g)
    if pars['p2']>0:nm.add_all_qubit_quantum_error(depolarizing_error(pars['p2'],2),'cx')
    return nm

def _decompose_state_preparation(qc,max_rounds=12):
    work=qc; targets={'state_preparation','initialize','isometry'}
    for _ in range(int(max_rounds)):
        if not ({inst.operation.name for inst in work.data}&targets):break
        work=work.decompose()
    return work

def _aer_ready_circuit(qc,seed=42):
    from qiskit import transpile
    work=_decompose_state_preparation(qc); tqc=transpile(work,basis_gates=_AER_BASIS,optimization_level=0,seed_transpiler=int(seed)); bad={n for n in tqc.count_ops() if n in {'state_preparation','initialize','isometry'}}
    if bad:tqc=transpile(work.decompose(reps=12),basis_gates=_AER_BASIS,optimization_level=0,seed_transpiler=int(seed))
    return tqc

def noisy_project_batch(root,encoding,X,cfg,level='low',seed=42,encoding_config=None,measurement_scheme=None):
    if level=='noiseless':
        from .quantum_projection import project_batch
        return project_batch(root,encoding,X,cfg,encoding_config=encoding_config,seed=seed,measurement_scheme=measurement_scheme)[0]
    from qiskit_aer import AerSimulator
    scheme=measurement_scheme or cfg.get('primary_measurement','z_zz_unique_ring'); sim=AerSimulator(method='density_matrix',noise_model=_noise_model(level),seed_simulator=int(seed),basis_gates=_AER_BASIS); Z=[]
    for i,row in enumerate(np.asarray(X)):
        qc=_aer_ready_circuit(build_bound_circuit(root,encoding,row,cfg,encoding_config),seed+i); qc.save_density_matrix(); rho=np.asarray(sim.run(qc,shots=None).result().data(0)['density_matrix'],complex); p=np.clip(np.real(np.diag(rho)),0,None); p=p/p.sum(); n=qc.num_qubits; states=np.arange(2**n,dtype=np.uint64); signs=np.array([1.0-2.0*((states>>q)&1) for q in range(n)],float); spec=observable_spec(n,scheme); feat=[float(np.dot(signs[q],p)) for q in spec['z']]+[float(np.dot(signs[a]*signs[b],p)) for a,b in spec['zz']]; Z.append(feat)
    return np.asarray(Z,float)
