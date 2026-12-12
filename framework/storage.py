"""Atomic checkpoints and reproducible run metadata."""
import json
import hashlib
from pathlib import Path
import pandas as pd


def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True,default=str));tmp.replace(path)


def atomic_csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


def collect(folder, target):
    frames=[pd.read_csv(p) for p in sorted(folder.glob('*.csv')) if p.stat().st_size>1]
    if frames: atomic_csv(target,pd.concat(frames,ignore_index=True))
