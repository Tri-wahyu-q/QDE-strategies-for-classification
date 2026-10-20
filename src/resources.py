from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .encodings import build_bound_circuit,encoding_config_hash


def _twoq_depth(qc):
    try: return int(qc.depth(filter_function=lambda inst: len(inst.qubits)==2))
    except Exception:
        # Conservative layer scheduler fallback.
        last=[0]*qc.num_qubits; best=0
        for inst in qc.data:
            qs=[qc.find_bit(q).index for q in inst.qubits]
            if len(qs)==2:
                layer=max(last[q] for q in qs)+1
                for q in qs: last[q]=layer
                best=max(best,layer)
        return int(best)


def _decompose_for_transpile(qc,max_rounds=16):
    work=qc
    targets={'state_preparation','initialize','isometry'}
    for _ in range(int(max_rounds)):
        names={inst.operation.name for inst in work.data}
        if not (names & targets): break
        work=work.decompose()
    return work


def circuit_metrics(qc,cfg):
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    res=cfg['resource_profile']; basis=list(res['basis_gates']); opt=int(res['transpile_optimization_level']); seed=int(res.get('seed_transpiler',cfg['random_seed']))
    logical_counts=qc.count_ops(); work=_decompose_for_transpile(qc)
    tqc=transpile(work,basis_gates=basis,optimization_level=opt,seed_transpiler=seed)
    counts=tqc.count_ops(); twoq=sum(1 for inst in tqc.data if len(inst.qubits)==2); oneq=sum(1 for inst in tqc.data if len(inst.qubits)==1)
    row={'n_qubits':int(qc.num_qubits),'logical_depth':int(qc.depth()),'logical_gate_count':int(sum(logical_counts.values())),'transpiled_depth':int(tqc.depth()),'transpiled_gate_count':int(sum(counts.values())),'oneq_gate_count':int(oneq),'twoq_gate_count':int(twoq),'cx_count':int(counts.get('cx',0)),'twoq_depth':_twoq_depth(tqc),'transpiled_counts':str(dict(counts))}
    if qc.num_qubits<=1:
        row.update({'lnn_depth':int(tqc.depth()),'lnn_twoq_gate_count':int(twoq),'lnn_twoq_depth':_twoq_depth(tqc)})
    else:
        cmap=CouplingMap.from_line(qc.num_qubits,bidirectional=True)
        try:
            lqc=transpile(work,basis_gates=basis,coupling_map=cmap,optimization_level=opt,seed_transpiler=seed)
        except Exception as e:
            # One explicit aggressive decomposition retry. Failure is fatal:
            # V5OPT never silently records NaN for LNN metrics.
            try:
                lqc=transpile(work.decompose(reps=16),basis_gates=basis,coupling_map=cmap,optimization_level=opt,seed_transpiler=seed)
            except Exception as e2:
                raise RuntimeError(f'LNN transpilation failed: first={e}; retry={e2}') from e2
        row.update({'lnn_depth':int(lqc.depth()),'lnn_twoq_gate_count':int(sum(1 for inst in lqc.data if len(inst.qubits)==2)),'lnn_twoq_depth':_twoq_depth(lqc)})
    return row


def _profile_rows(dimension:int,encoding:str,cfg:dict):
    rng=np.random.default_rng(int(cfg['random_seed'])+int(dimension)*101)
    n=int(cfg['resource_profile'].get('amplitude_profile_samples',8)) if encoding.lower()=='amplitude' else int(cfg['resource_profile'].get('generic_profile_samples',1))
    rows=[]
    for i in range(max(1,n)):
        if encoding.lower()=='basis': x=(np.arange(dimension)+i)%2
        else: x=np.clip(np.linspace(0.17,2.71,dimension)+rng.normal(0,0.03,dimension),0.01,np.pi)
        rows.append(np.asarray(x,float))
    return np.asarray(rows)


def profile_encoding_config(root: str|Path,cfg:dict,encoding:str,dimension:int,encoding_config:dict):
    from qiskit.quantum_info import Statevector
    rows=[]; ch=encoding_config_hash(encoding,encoding_config)
    for sample,x in enumerate(_profile_rows(dimension,encoding,cfg)):
        t0=time.perf_counter(); qc=build_bound_circuit(root,encoding,x,cfg,encoding_config); build_t=time.perf_counter()-t0
        t1=time.perf_counter(); Statevector.from_instruction(qc); sim_t=time.perf_counter()-t1
        met=circuit_metrics(qc,cfg)
        rows.append({'encoding':encoding,'dimension':int(dimension),'config_hash':ch,'encoding_config_json':__import__('json').dumps(encoding_config,sort_keys=True),'sample':sample,'build_time_s':float(build_t),'statevector_time_s':float(sim_t),'state_preparation_time_s':float(build_t+sim_t),'state_preparation_cost':float(met['transpiled_gate_count']),**met})
    return pd.DataFrame(rows)


def summarize_resources(raw:pd.DataFrame):
    keys=['encoding','dimension','config_hash','encoding_config_json']; nums=['n_qubits','logical_depth','logical_gate_count','transpiled_depth','transpiled_gate_count','oneq_gate_count','twoq_gate_count','cx_count','twoq_depth','lnn_depth','lnn_twoq_gate_count','lnn_twoq_depth','build_time_s','statevector_time_s','state_preparation_time_s','state_preparation_cost']
    ag={c:'median' for c in nums if c in raw.columns}
    return raw.groupby(keys,as_index=False).agg(ag)
