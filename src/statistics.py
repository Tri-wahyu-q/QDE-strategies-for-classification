from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare,wilcoxon,t as student_t


def _quantum(df,classifier=None,scope='primary10'):
    q=df[(df.status=='OK') & (~df.encoding_group.eq('classical'))].copy() if 'encoding_group' in df else df[df.status=='OK'].copy()
    if classifier is not None:q=q[q.classifier.eq(classifier)]
    if scope=='primary10' and 'encoding_group' in q:q=q[q.encoding_group.eq('primary')]
    return q

def holm_adjust(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); adj=np.empty(m,float); running=0.0
    for rank,idx in enumerate(order): running=max(running,(m-rank)*p[idx]); adj[idx]=min(1.0,running)
    return adj

def rank_biserial_from_diffs(d):
    d=np.asarray(d,float); d=d[np.isfinite(d)&(d!=0)]
    if len(d)==0:return 0.0
    ranks=pd.Series(np.abs(d)).rank(method='average').to_numpy(); pos=ranks[d>0].sum(); neg=ranks[d<0].sum(); return float((pos-neg)/(pos+neg))

def dataset_scores(results,metric='macro_f1',classifier=None,scope='primary10'):
    q=_quantum(results,classifier,scope); return q.groupby(['dataset','encoding'],as_index=False)[metric].mean()

def repeat_uncertainty(results,metric='macro_f1',classifier=None,scope='primary10'):
    q=_quantum(results,classifier,scope).groupby(['dataset','encoding','repeat'],as_index=False)[metric].mean(); rows=[]
    for (ds,enc),g in q.groupby(['dataset','encoding']):
        vals=g[metric].to_numpy(float); n=len(vals); mean=float(vals.mean()); sd=float(vals.std(ddof=1)) if n>1 else np.nan; sem=sd/np.sqrt(n) if n>1 else np.nan; tcrit=float(student_t.ppf(.975,n-1)) if n>1 else np.nan; half=tcrit*sem if n>1 else np.nan; rows.append({'dataset':ds,'encoding':enc,'classifier':classifier,'mean':mean,'sd_between_repeats':sd,'n_repeats':n,'ci95_low':mean-half if n>1 else np.nan,'ci95_high':mean+half if n>1 else np.nan,'note':'descriptive repeat uncertainty; datasets are inferential blocks'})
    return pd.DataFrame(rows)

def friedman_dataset_blocks(results,metric='macro_f1',classifier=None,scope='primary10'):
    scores=dataset_scores(results,metric,classifier,scope); piv=scores.pivot(index='dataset',columns='encoding',values=metric).dropna(axis=0,how='any')
    if piv.shape[0]<3 or piv.shape[1]<3:return pd.DataFrame([{'classifier':classifier,'n_blocks':piv.shape[0],'n_encodings':piv.shape[1],'chi2':np.nan,'p_value':np.nan,'status':'INSUFFICIENT'}]),pd.DataFrame()
    stat,p=friedmanchisquare(*[piv[c].values for c in piv.columns]); ranks=piv.rank(axis=1,ascending=False,method='average').mean(axis=0); return pd.DataFrame([{'classifier':classifier,'block':'dataset','n_blocks':piv.shape[0],'n_encodings':piv.shape[1],'chi2':float(stat),'p_value':float(p),'status':'OK'}]),pd.DataFrame([{'classifier':classifier,'encoding':e,'average_rank':float(r),'n_blocks':piv.shape[0]} for e,r in ranks.items()])

def pairwise_wilcoxon_dataset_blocks(results,metric='macro_f1',classifier=None,scope='primary10'):
    scores=dataset_scores(results,metric,classifier,scope); piv=scores.pivot(index='dataset',columns='encoding',values=metric); rows=[]
    for a,b in itertools.combinations(piv.columns,2):
        z=piv[[a,b]].dropna()
        if len(z)<3:continue
        d=z[a].values-z[b].values
        try: stat,p=wilcoxon(d,zero_method='wilcox',alternative='two-sided')
        except Exception: stat,p=np.nan,1.0
        rows.append({'classifier':classifier,'A':a,'B':b,'block':'dataset','n_blocks':len(z),'W':float(stat) if np.isfinite(stat) else np.nan,'p_raw':float(p),'rank_biserial':rank_biserial_from_diffs(d),'mean_diff':float(np.mean(d))})
    out=pd.DataFrame(rows)
    if len(out):out['p_holm']=holm_adjust(out.p_raw.values)
    return out
