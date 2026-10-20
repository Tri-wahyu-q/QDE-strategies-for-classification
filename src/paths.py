from __future__ import annotations
from pathlib import Path
import os


def find_project_root(start: str|Path|None=None)->Path:
    candidates=[]
    env=os.environ.get('QDEBENCH_ROOT')
    if env: candidates.append(Path(env))
    if start: candidates.append(Path(start))
    candidates += [Path.cwd(),Path('/content/drive/MyDrive/QDEBench_RQ1_V6'),Path('/content/QDEBench_RQ1_V6')]
    for c in candidates:
        try: c=c.expanduser().resolve()
        except Exception: continue
        if (c/'config/experiment_config.yaml').exists(): return c
        if (c.parent/'config/experiment_config.yaml').exists(): return c.parent
    raise FileNotFoundError('QDEBench_RQ1_V6 root not found. Set QDEBENCH_ROOT or place project in MyDrive/QDEBench_RQ1_V6.')
