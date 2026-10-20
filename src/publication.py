from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def primary_accuracy_f1_table(results,primary_encodings,mode='optimized',classifier='PROJECTED_RBF',datasets=None):
    q=results[(results.status=='OK')&(results['mode'].eq(mode))&(results.classifier.eq(classifier))&(results.encoding.isin(primary_encodings))].copy()
    if datasets is None:datasets=list(dict.fromkeys(q.dataset.tolist()))
    agg=q.groupby(['encoding','dataset'],as_index=False).agg(Accuracy=('accuracy','mean'),F1=('macro_f1','mean'))
    rows=[]
    for enc in primary_encodings:
        row={('','encoding'):enc}
        g=agg[agg.encoding.eq(enc)].set_index('dataset')
        for ds in datasets:
            row[(ds,'Accuracy')]=float(g.loc[ds,'Accuracy']) if ds in g.index else np.nan
            row[(ds,'F1')]=float(g.loc[ds,'F1']) if ds in g.index else np.nan
        rows.append(row)
    out=pd.DataFrame(rows); out.columns=pd.MultiIndex.from_tuples(out.columns); return out


def save_primary_accuracy_f1_table(results,cfg,run_paths,mode='optimized',classifier='PROJECTED_RBF'):
    table=primary_accuracy_f1_table(results,cfg['primary_encodings'],mode,classifier,cfg['datasets']); base=Path(run_paths['tables'])/f'primary10_{mode}_{classifier.lower()}_accuracy_f1'
    table.to_csv(base.with_suffix('.csv'),index=False); flat=table.copy(); flat.columns=['encoding' if a=='' else f'{a}_{b}' for a,b in flat.columns]; flat.to_excel(base.with_suffix('.xlsx'),index=False); return table
