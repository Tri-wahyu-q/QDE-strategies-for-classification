from __future__ import annotations
from pathlib import Path
import math
import numpy as np
from scipy.stats import entropy
from .quantum_projection import statevector_from_row,project_statevector

def fidelity(a,b):return float(abs(np.vdot(a,b))**2)
def sample_pair_fidelities(states,n_pairs=512,seed=42):
    rng=np.random.default_rng(seed); n=len(states); out=[]
    if n<2:return np.array([])
    for _ in range(int(n_pairs)):
        i,j=rng.choice(n,2,replace=False); out.append(fidelity(states[i],states[j]))
    return np.asarray(out)
def within_between_fidelity(states,y,n_pairs=512,seed=42):
    rng=np.random.default_rng(seed); y=np.asarray(y); n=len(y); win=[];bet=[]
    for _ in range(int(n_pairs)*4):
        i,j=rng.choice(n,2,replace=False); (win if y[i]==y[j] else bet).append(fidelity(states[i],states[j]))
        if len(win)>=n_pairs and len(bet)>=n_pairs:break
    return np.mean(win) if win else np.nan,np.mean(bet) if bet else np.nan
def kernel_effective_rank(Z):
    Z=np.asarray(Z,float); Z=Z-Z.mean(axis=0,keepdims=True); K=Z@Z.T; vals=np.clip(np.linalg.eigvalsh((K+K.T)/2),0,None); s=vals.sum(); return float((s*s)/(np.square(vals).sum()+1e-15)) if s>0 else 0.0
def haar_fidelity_sample(dim,n,seed=42):
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(int(n)):
        a=rng.normal(size=dim)+1j*rng.normal(size=dim);a/=np.linalg.norm(a);b=rng.normal(size=dim)+1j*rng.normal(size=dim);b/=np.linalg.norm(b);vals.append(abs(np.vdot(a,b))**2)
    return np.asarray(vals)
def expressibility_kl(states,n_pairs=500,bins=30,seed=42):
    obs=sample_pair_fidelities(states,n_pairs,seed);ref=haar_fidelity_sample(states.shape[1],len(obs),seed+7);edges=np.linspace(0,1,bins+1);p,_=np.histogram(obs,bins=edges);q,_=np.histogram(ref,bins=edges);p=(p+1e-9);q=(q+1e-9);p=p/p.sum();q=q/q.sum();return float(entropy(p,q))
def _reduced_single_qubit_rho(state,n,q):
    psi=np.asarray(state).reshape([2]*n);psi=np.moveaxis(psi,q,0).reshape(2,-1);return psi@psi.conj().T
def entanglement_metrics(state):
    n=int(round(math.log2(len(state))));
    if n<=1:return 0.0,0.0
    pur=[];ents=[]
    for q in range(n):
        rho=_reduced_single_qubit_rho(state,n,q);pur.append(float(np.real(np.trace(rho@rho))));ev=np.clip(np.linalg.eigvalsh(rho).real,1e-15,1);ents.append(float(-(ev*np.log2(ev)).sum()))
    return float(2*(1-np.mean(pur))),float(np.mean(ents))
def input_qfi_frobenius(root,encoding,x,cfg,encoding_config=None,eps=1e-3):
    if encoding.lower()=='basis':return np.nan
    x=np.asarray(x,float);psi=statevector_from_row(root,encoding,x,cfg,encoding_config);deriv=[]
    for j in range(len(x)):
        xp=x.copy();xm=x.copy();xp[j]+=eps;xm[j]-=eps;deriv.append((statevector_from_row(root,encoding,xp,cfg,encoding_config)-statevector_from_row(root,encoding,xm,cfg,encoding_config))/(2*eps))
    d=len(deriv);F=np.zeros((d,d),float)
    for i in range(d):
        for j in range(d):F[i,j]=4*np.real(np.vdot(deriv[i],deriv[j])-np.vdot(deriv[i],psi)*np.vdot(psi,deriv[j]))
    return float(np.linalg.norm(F,'fro'))
def compute_quantum_metrics(root,cfg,encoding,X,y,seed=42,encoding_config=None):
    qm=cfg['quantum_metrics'];rng=np.random.default_rng(seed);n=min(int(qm['state_samples']),len(X));idx=rng.choice(len(X),size=n,replace=False);states=np.asarray([statevector_from_row(root,encoding,X[i],cfg,encoding_config) for i in idx]);yy=np.asarray(y)[idx];Z=np.asarray([project_statevector(s,cfg['primary_measurement']) for s in states]);pf=sample_pair_fidelities(states,int(qm['pair_samples']),seed);wf,bf=within_between_fidelity(states,yy,int(qm['pair_samples']//2),seed+1);ent=[entanglement_metrics(s) for s in states];qn=min(int(qm['qfi_samples']),n);qfi=[input_qfi_frobenius(root,encoding,X[i],cfg,encoding_config,float(qm['qfi_epsilon'])) for i in idx[:qn]]
    return {'encoding':encoding,'state_samples':n,'pair_fidelity_mean':float(np.mean(pf)),'pair_fidelity_std':float(np.std(pf)),'within_class_fidelity':float(wf),'between_class_fidelity':float(bf),'fidelity_separation':float(wf-bf),'kernel_effective_rank':kernel_effective_rank(Z),'data_state_expressibility_kl':expressibility_kl(states,int(qm['expressibility_pairs']),seed+2),'meyer_wallach_Q':float(np.mean([a for a,b in ent])),'mean_single_qubit_entanglement_entropy':float(np.mean([b for a,b in ent])),'input_qfi_frobenius_norm':float(np.nanmean(qfi)) if not np.all(np.isnan(qfi)) else np.nan,'qfi_samples':qn}
