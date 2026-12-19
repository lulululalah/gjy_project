"""Paired CAD replay on frozen rivet endpoints for the 25-aircraft experiment."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from cad.rivets import bounds, face_signature, mapped, match_signatures
from geometry.measure import load_step

DETECTOR = ROOT / 'build/Release/Detector.exe'
INDEX = ROOT / 'results/paper_evidence_completion_20261214/stage2/index.json'
SUMMARY = ROOT / 'results/cosmetic_safety_fix_20261214/cad/summary.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cosmetic(path):
    with path.open(encoding='utf-8-sig') as stream:
        return {int(r['face_id']) for r in csv.DictReader(stream) if int(r['pred_label']) == 2}


def transfer(source, current, ids):
    if not ids or digest(source) == digest(current):
        return {i: i for i in sorted(ids)}
    original = load_step(source)
    faces = mapped(original)
    signatures = {i: face_signature(faces.FindKey(i)) for i in sorted(ids)}
    low, high = bounds(original)
    mapping, _ = match_signatures(signatures, load_step(current), np.linalg.norm(high - low))
    return mapping


def replay_split(current, count, selected):
    # The only changed input is the DC-10. Reuse its endpoint only on the
    # same explicit reconstruction failure as the original run.
    labels = OUT / 'dc10.csv'
    with labels.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['face_id', 'pred_label'])
        writer.writerows((i, 2 if i in selected else 0) for i in range(1, count + 1))
    candidate = OUT / 'dc10_candidate.step'
    if candidate.exists():
        raise FileExistsError(candidate)
    op = subprocess.run([DETECTOR, '--rebuild-split-window-skins', current, labels, candidate],
                        cwd=ROOT, capture_output=True, text=True, timeout=600)
    log = (op.stdout + op.stderr).strip()
    (OUT / 'dc10.log').write_text(log + '\n', encoding='utf-8')
    if op.returncode != 1 or 'Split-window skin rebuild produced an unusable result' not in log or candidate.exists():
        raise RuntimeError(f'Check the new DC-10 result before comparing endpoints: {log}')
    return log


def main():
    index = json.loads(INDEX.read_text(encoding='utf-8'))
    records = json.loads(SUMMARY.read_text(encoding='utf-8'))
    bindings = {case['model_name']: case for case in index['cases']}
    assert len(records) == len(bindings) == 25
    assert digest(DETECTOR) == index['detector_sha256']
    results = []
    for rec in sorted(records, key=lambda r: r['route'] != 'split'):
        name = rec['model_name']
        print(name, flush=True)
        case = bindings[name]
        source, current, final = [ROOT / rec[key]['path'] for key in ('original', 'rivet_endpoint', 'final')]
        initial = current.parent / 'original.pred.csv'
        previous = current.parent / 'surface_candidates.csv'
        assert digest(source) == case['inputs']['original'] == rec['original']['sha256']
        assert digest(current) == case['inputs']['intermediate'] == rec['rivet_endpoint']['sha256']
        assert digest(initial) == case['inputs']['original_predictions'] == rec['original_predictions_sha256']
        assert digest(final) == rec['final']['sha256']
        assert digest(previous) == rec['operator_predictions_sha256']
        mapping = transfer(source, current, cosmetic(initial))
        selected = set(mapping.values())
        assert len(selected) == len(mapping) == rec['original_surface_candidates']
        assert selected == set(case['stage1_mapped_cosmetic_face_ids'])
        prior = cosmetic(previous)
        assert len(prior) == rec['operator_candidates']
        row = dict(aircraft=name, mapping=mapping, added=sorted(selected-prior),
                   dropped=sorted(prior-selected), final_sha256=digest(final))
        if selected != prior:
            if rec['route'] != 'split' or rec['surface_operation_succeeded'] or digest(current) != digest(final):
                raise ValueError(f'Additional CAD replay required for {name}')
            row['replay'] = replay_split(current, rec['rivet_endpoint']['faces'], selected)
        results.append(row)
    report = dict(detector_sha256=digest(DETECTOR), index_sha256=digest(INDEX),
                  cad_summary_sha256=digest(SUMMARY), aircraft=len(results),
                  transferred=sum(len(r['mapping']) for r in results),
                  identical_selections=sum('replay' not in r for r in results), cases=results)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print({k: v for k, v in report.items() if k != 'cases'})


if __name__ == '__main__':
    main()
