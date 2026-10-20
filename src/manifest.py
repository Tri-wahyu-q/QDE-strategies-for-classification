from __future__ import annotations
from pathlib import Path
from .utils import sha256_file,write_json


def build_source_manifest(root,cfg,run_paths=None):
    """Hash the complete V6 source/provenance surface used by a run.

    When executed after Notebook 00, this also captures any D'Amore/vendor assets
    copied into the V6 project. The manifest never includes itself.
    """
    root=Path(root); rows=[]
    root_files=['README.md','CHANGELOG_V6.md','requirements_colab.txt','BUILD_VALIDATION.json']
    paths=[]
    for name in root_files:
        p=root/name
        if p.is_file(): paths.append(p)
    for relbase in ['config','src','notebooks','reference/damore','vendor/QK','legacy']:
        base=root/relbase
        if not base.exists(): continue
        paths.extend(p for p in sorted(base.rglob('*')) if p.is_file() and '__pycache__' not in p.parts)
    for p in paths:
        if p.name in {'source_manifest_v6.json','source_manifest.json'} and p.parent==root:
            continue
        rows.append({'path':str(p.relative_to(root)),'sha256':sha256_file(p),'size_bytes':p.stat().st_size})
    out={'protocol_version':cfg['protocol_version'],'run_id':cfg['run_id'],'sources':rows}
    target=(run_paths['metadata']/'source_manifest.json') if run_paths else (root/'source_manifest_v6.json')
    write_json(target,out); return out
