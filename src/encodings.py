from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import math, re
import numpy as np
from sklearn.model_selection import ParameterGrid
from .damore_adapter import build_iqp, build_trotter
from .utils import stable_hash

PRIMARY_ENCODINGS=['Basis','Amplitude','RotX','3D','DenseAngle','3D_CNOT','DataReuploading','ZZFeatureMap','IQP','Trotterized']
HYBRID_ENCODINGS=['Basis_ZZFeatureMap','Basis_IQP','Basis_Trotterized','RotX_ZZFeatureMap','RotX_IQP','RotX_Trotterized','3D_ZZFeatureMap','3D_IQP','3D_Trotterized']
_TEMPLATE_CACHE={}


def all_quantum_encodings(cfg):
    return list(cfg.get('primary_encodings',cfg.get('encodings',PRIMARY_ENCODINGS)))+list(cfg.get('hybrid_encodings',[]))


def _qiskit():
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    try:
        from qiskit.circuit.library import ZZFeatureMap,StatePreparation
    except Exception:
        from qiskit.circuit.library import StatePreparation; ZZFeatureMap=None
    return QuantumCircuit,ParameterVector,ZZFeatureMap,StatePreparation


def _natural_param_key(p):
    s=getattr(p,'name',str(p)); nums=re.findall(r'\d+',s); return (s.split('[')[0].split('_')[0],int(nums[-1]) if nums else -1,s)

def ordered_parameters(qc): return sorted(list(qc.parameters),key=_natural_param_key)

def fixed_encoding_config(cfg,encoding): return deepcopy((cfg.get('fixed_encoding_configs') or {}).get(str(encoding),{}))

def encoding_configurations(cfg,encoding):
    spec=(cfg.get('encoding_search_space') or {}).get(str(encoding))
    if spec is None: raise KeyError(f'No search space for {encoding}')
    if isinstance(spec,list): configs=[dict(x) for x in spec]
    elif isinstance(spec,dict): configs=[dict(x) for x in ParameterGrid(spec)]
    else: raise TypeError(type(spec))
    return sorted(configs,key=lambda x:stable_hash(x,32))

def encoding_config_hash(encoding,encoding_config): return stable_hash({'encoding':str(encoding),'config':dict(encoding_config)},20)

def _resolved_config(cfg,encoding,encoding_config): return fixed_encoding_config(cfg,encoding) if encoding_config is None else deepcopy(dict(encoding_config))


def _entangle(qc,topology):
    n=qc.num_qubits
    if n<=1:return
    top=str(topology).lower()
    for i in range(n-1): qc.cx(i,i+1)
    if top=='ring' and n>2: qc.cx(n-1,0)
    elif top not in {'linear','ring'}: raise ValueError(f'Unsupported topology={topology}')


def _stateprep_from_features(qc,StatePreparation,xrow):
    d=len(xrow); q=qc.num_qubits; size=2**q; amps=np.zeros(size,dtype=complex); amps[:min(d,size)]=xrow[:size]
    norm=np.linalg.norm(amps); amps[0]=1.0 if norm<1e-12 else amps[0]
    if norm>=1e-12: amps/=norm
    qc.append(StatePreparation(amps,normalize=True),range(q))


def parameterized_template(root,encoding,dimension,cfg,encoding_config=None):
    QuantumCircuit,ParameterVector,ZZFeatureMap,_=_qiskit(); enc=str(encoding).lower(); d=int(dimension); ec=_resolved_config(cfg,encoding,encoding_config)
    key=(str(Path(root).resolve()),enc,d,stable_hash(ec,24),int(cfg.get('damore',{}).get('trotter_initialization_seed',20260821)))
    if key in _TEMPLATE_CACHE:return _TEMPLATE_CACHE[key]
    x=ParameterVector('x',d)
    if enc=='rotx':
        scale=float(ec.get('angle_scale',1)); reps=int(ec.get('reps',1)); qc=QuantumCircuit(d,name='RotX')
        for _ in range(reps):
            for i in range(d): qc.rx(scale*x[i],i)
    elif enc=='3d':
        scale=float(ec.get('angle_scale',1)); reps=int(ec.get('reps',1)); qc=QuantumCircuit(d,name='3D')
        for _ in range(reps):
            for i in range(d): qc.rx(scale*x[i],i); qc.ry(scale*x[i],i); qc.rz(scale*x[i],i)
    elif enc=='denseangle':
        scale=float(ec.get('angle_scale',1)); reps=int(ec.get('reps',1)); nq=int(math.ceil(d/2)); qc=QuantumCircuit(nq,name='DenseAngle')
        for _ in range(reps):
            for q in range(nq):
                a,b=2*q,2*q+1
                if a<d: qc.ry(scale*x[a],q)
                if b<d: qc.rz(scale*x[b],q)
    elif enc=='3d_cnot':
        scale=float(ec.get('angle_scale',1)); reps=int(ec.get('reps',1)); top=str(ec.get('topology','ring')); qc=QuantumCircuit(d,name='3D_CNOT')
        for _ in range(reps):
            for i in range(d): qc.rx(scale*x[i],i); qc.ry(scale*x[i],i); qc.rz(scale*x[i],i)
            _entangle(qc,top)
    elif enc=='datareuploading':
        scale=float(ec.get('angle_scale',1)); layers=int(ec.get('layers',1)); top=str(ec.get('topology','ring')); qc=QuantumCircuit(d,name='DataReuploading')
        for _ in range(layers):
            for i in range(d): qc.ry(scale*x[i],i); qc.rz(scale*x[i],i)
            _entangle(qc,top)
    elif enc=='zzfeaturemap':
        reps=int(ec.get('reps',2)); ent=str(ec.get('entanglement','linear'))
        if ZZFeatureMap is not None: qc=ZZFeatureMap(feature_dimension=d,reps=reps,entanglement=ent)
        else:
            from qiskit.circuit.library import zz_feature_map
            qc=zz_feature_map(feature_dimension=d,reps=reps,entanglement=ent)
    elif enc=='iqp':
        reps=int(ec.get('reps',1)); base=build_iqp(root,d); qc=QuantumCircuit(d,name='IQP')
        for _ in range(reps): qc.compose(base,inplace=True)
    elif enc=='trotterized':
        steps=int(ec.get('trotter_steps',20)); qc=build_trotter(root,d,T=steps,initialization_seed=int(cfg.get('damore',{}).get('trotter_initialization_seed',20260821)))
    else: raise KeyError(f'{encoding} has no parameterized template')
    _TEMPLATE_CACHE[key]=qc; return qc


def _bound_zz_map(xrow,reps,entanglement):
    QuantumCircuit,_,ZZFeatureMap,_=_qiskit(); d=len(xrow)
    if ZZFeatureMap is not None: zz=ZZFeatureMap(feature_dimension=d,reps=int(reps),entanglement=str(entanglement))
    else:
        from qiskit.circuit.library import zz_feature_map
        zz=zz_feature_map(feature_dimension=d,reps=int(reps),entanglement=str(entanglement))
    params=ordered_parameters(zz)
    if len(params)!=d: raise ValueError(f'ZZFeatureMap expected {d} free params, got {len(params)}')
    return zz.assign_parameters(dict(zip(params,map(float,xrow))),inplace=False)


def _apply_hybrid_base(qc, base, xrow, ec):
    """Apply the first stage of a sequential hybrid on the existing register.

    Basis-first hybrids receive fold-safe binary features from FoldPreprocessor.
    RotX/3D-first hybrids receive fold-safe angle-scaled features.
    """
    base=str(base).lower(); xrow=np.asarray(xrow,float).ravel(); d=len(xrow)
    if qc.num_qubits != d:
        raise ValueError(f'Hybrid base requires one qubit per feature: qubits={qc.num_qubits}, d={d}')
    reps=int(ec.get('base_reps',1)); scale=float(ec.get('angle_scale',1.0))
    if base=='basis':
        for i,b in enumerate(xrow):
            if b>=0.5: qc.x(i)
        return
    for _ in range(reps):
        if base=='rotx':
            for i in range(d): qc.rx(scale*float(xrow[i]),i)
        elif base=='3d':
            for i in range(d):
                v=scale*float(xrow[i]); qc.rx(v,i); qc.ry(v,i); qc.rz(v,i)
        else:
            raise KeyError(f'Unsupported hybrid base={base}')


def _bound_iqp_map(root, xrow, cfg, reps=1):
    d=len(xrow); base=build_iqp(root,d); QuantumCircuit,_,_,_=_qiskit(); qc=QuantumCircuit(d,name='IQP_stage')
    for _ in range(int(reps)): qc.compose(base,inplace=True)
    params=ordered_parameters(qc)
    if len(params)!=d: raise ValueError(f'IQP stage expected {d} free params, got {len(params)}')
    return qc.assign_parameters(dict(zip(params,map(float,xrow))),inplace=False)


def _append_trotter_evolution(qc, xrow, steps):
    """Append only Huang-E3/D'Amore Trotter evolution, without its Haar initialization.

    D'Amore's standalone Trotter_HuangE3 begins by initializing every qubit to a
    random single-qubit state. In a sequential hybrid that initialization would
    overwrite the Basis/RotX/3D first stage, so the hybrid intentionally reuses
    only the E3 evolution block (RZZ/RYY/RXX) on the already encoded state.
    """
    xrow=np.asarray(xrow,float).ravel(); d=len(xrow); T=int(steps)
    if T<1: raise ValueError('trotter_steps must be >=1')
    if qc.num_qubits!=d: raise ValueError('Trotter hybrid stage requires d qubits')
    t=d/3.0
    for _ in range(T):
        for i in range(d):
            theta=2.0*t/T*float(xrow[i]); j=(i+1)%d
            qc.rzz(theta,i,j); qc.ryy(theta,i,j); qc.rxx(theta,i,j)


def _hybrid_parts(encoding):
    parts=str(encoding).split('_',1)
    if len(parts)!=2: return None
    base,second=parts
    if base not in {'Basis','RotX','3D'} or second not in {'ZZFeatureMap','IQP','Trotterized'}: return None
    return base,second


def build_bound_circuit(root,encoding,xrow,cfg,encoding_config=None):
    QuantumCircuit,_,_,StatePreparation=_qiskit(); xrow=np.asarray(xrow,float).ravel(); enc=str(encoding).lower(); ec=_resolved_config(cfg,encoding,encoding_config)
    if enc=='basis':
        qc=QuantumCircuit(len(xrow),name='Basis')
        for i,b in enumerate(xrow):
            if b>=0.5: qc.x(i)
        return qc
    if enc=='amplitude':
        d=len(xrow); q=int(math.ceil(math.log2(max(2,d)))); qc=QuantumCircuit(q,name='Amplitude'); _stateprep_from_features(qc,StatePreparation,xrow); return qc

    hybrid=_hybrid_parts(encoding)
    if hybrid is not None:
        base,second=hybrid; d=len(xrow)
        # V6 primary hybrid benchmark contract: d=4 -> exactly 4 qubits.
        if int(cfg.get('primary_dimension',d))==4 and d!=4:
            raise ValueError(f'{encoding}: V6 hybrid benchmark expects d=4, got d={d}')
        qc=QuantumCircuit(d,name=str(encoding)); _apply_hybrid_base(qc,base,xrow,ec)
        if second=='ZZFeatureMap':
            zz=_bound_zz_map(xrow,int(ec.get('zz_reps',1)),str(ec.get('entanglement','linear'))); qc.compose(zz,inplace=True)
        elif second=='IQP':
            iq=_bound_iqp_map(root,xrow,cfg,int(ec.get('iqp_reps',1))); qc.compose(iq,inplace=True)
        elif second=='Trotterized':
            _append_trotter_evolution(qc,xrow,int(ec.get('trotter_steps',20)))
        return qc

    qc=parameterized_template(root,encoding,len(xrow),cfg,ec); params=ordered_parameters(qc)
    if len(params)!=len(xrow): raise ValueError(f'{encoding}: expected {len(xrow)} free params, got {len(params)}: {[p.name for p in params]}')
    return qc.assign_parameters(dict(zip(params,map(float,xrow))),inplace=False)

def qubit_count_for_encoding(encoding,dimension):
    e=str(encoding).lower(); d=int(dimension)
    if e=='amplitude': return int(math.ceil(math.log2(max(2,d))))
    if e=='denseangle': return int(math.ceil(d/2))
    return d


def search_space_registry(cfg):
    rows=[]
    for enc in all_quantum_encodings(cfg):
        for rank,ec in enumerate(encoding_configurations(cfg,enc)):
            rows.append({'encoding':enc,'encoding_group':'primary' if enc in cfg.get('primary_encodings',cfg['encodings']) else 'hybrid','config_rank':rank,'config':ec,'config_hash':encoding_config_hash(enc,ec)})
    return rows
