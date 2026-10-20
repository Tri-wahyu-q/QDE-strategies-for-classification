from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_mode_heatmap(results,path,title,classifier='PROJECTED_RBF',scope='primary'):
    df=results[(results.status=='OK')&(results.encoding_group!='classical')&(results.classifier.eq(classifier))].copy()
    if scope=='primary':df=df[df.encoding_group.eq('primary')]
    piv=df.groupby(['dataset','encoding']).macro_f1.mean().unstack(); fig,ax=plt.subplots(figsize=(12,6)); im=ax.imshow(piv.values,aspect='auto'); ax.set_xticks(range(len(piv.columns)),piv.columns,rotation=45,ha='right'); ax.set_yticks(range(len(piv.index)),piv.index)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v=piv.iloc[i,j]
            if np.isfinite(v):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7)
    ax.set_title(title);fig.colorbar(im,ax=ax,label='Macro-F1');fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig)


def save_cross_classifier_scatter(summary,path,title='Projected RBF vs Fidelity QSVM'):
    fig,ax=plt.subplots(figsize=(7,6)); ax.scatter(summary['projected_macro_f1'],summary['fidelity_macro_f1']);
    for _,r in summary.iterrows():ax.annotate(r['encoding'],(r['projected_macro_f1'],r['fidelity_macro_f1']),fontsize=7,xytext=(3,3),textcoords='offset points')
    lo=float(min(summary.projected_macro_f1.min(),summary.fidelity_macro_f1.min()));hi=float(max(summary.projected_macro_f1.max(),summary.fidelity_macro_f1.max()));ax.plot([lo,hi],[lo,hi],linestyle='--');ax.set_xlabel('Projected-feature RBF-SVM Macro-F1');ax.set_ylabel('Fidelity-kernel QSVM Macro-F1');ax.set_title(title);fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig)


def save_pareto_scatter(pareto,path,title):
    fig,ax=plt.subplots(figsize=(9,5.5))
    for _,r in pareto.iterrows():ax.scatter(r.transpiled_depth,r.macro_f1,s=35+12*r.n_qubits,marker='o' if bool(r.pareto_optimal) else 'x');ax.annotate(r.encoding,(r.transpiled_depth,r.macro_f1),fontsize=7,xytext=(3,3),textcoords='offset points')
    ax.set_xlabel('Mean transpiled depth');ax.set_ylabel('Mean dataset-level Macro-F1');ax.set_title(title);fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig)
