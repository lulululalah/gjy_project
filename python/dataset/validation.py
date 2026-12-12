"""Read-only verification of active CAD, labels, features and split bindings."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
CAD = DATA / 'plane_model'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):digest.update(block)
    return digest.hexdigest()

def verify():
    value=read(DATA/'manifest.json');models=value['models']
    if len(models)!=100 or len({r['dataset_id'] for r in models})!=100:raise ValueError('Expected 100 unique models')
    versions={r.get('extractor_sha256') for r in models}
    if len(versions)!=1 or None in versions:raise ValueError('Feature files mix exporter versions')
    for r in models:
        for path,key in [('step','step_sha256'),('labels','labels_sha256'),('source_step','source_sha256'),('features','features_sha256')]:
            if sha(DATA/r[path])!=r[key]:raise ValueError(f'Changed dataset asset: {r["dataset_id"]} {path}')
        if r.get('native') and sha(DATA/r['native'])!=r['native_sha256']:raise ValueError('Changed native source')
    for path,digest in value['input_sha256'].items():
        if sha(DATA/path)!=digest:raise ValueError(f'Changed partition: {path}')
    for key in ['group_id','source_sha256','step_sha256','geometry_fingerprint']:
        groups=defaultdict(set)
        for r in models:groups[r[key]].add(r['split'])
        if any(len(s)>1 for s in groups.values()):raise ValueError(f'Data leakage by {key}')
    if len(list((CAD/'after_two').iterdir()))!=100 or len(list((CAD/'source').iterdir()))!=100 or len(list((CAD/'label').glob('*.json')))!=100:raise ValueError('Unexpected active dataset files')
    from recognition.predict import load_bundle
    load_bundle(DATA)
    roles={'train','test'}|({'validation'} if value.get('validation_csv') else set())
    if {r['split'] for r in models}!=roles or set(value['partition_summary'])!=roles:
        raise ValueError('Partition metadata differs from active CSV roles')
    print(f'VERIFIED 100 CAD/source/label/feature bindings and {len(roles)} disjoint partitions',flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify()
