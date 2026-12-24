import gzip
import hashlib
import json
from pathlib import Path
from guru_passk.config import ROOT


def load_manifest():
    return json.loads((ROOT/'manifest.json').read_text())


def prepared(family, benchmark):
    return {row['index']:row for row in
            (json.loads(line) for line in (ROOT/'prepared'/family/(benchmark+'.jsonl')).open())}


def sample_seed(family, benchmark, index, sample, seed=20261215):
    # Same random streams across methods, distinct streams across samples.
    value=int.from_bytes(hashlib.sha256(f'{seed}:{family}:{benchmark}:{index}'.encode()).digest()[:7],'big')
    return value*32+sample


def read_gzip(path):
    with gzip.open(path,'rt') as handle:
        return [json.loads(line) for line in handle]


def write_gzip(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(temporary,'wt',compresslevel=1) as handle:
        for row in rows:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    temporary.replace(path)
