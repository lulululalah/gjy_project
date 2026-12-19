"""Run the current staged CAD processing and paired mesh experiments."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recognition.predict import load_bundle, predict_bundle, sha256
from cad.candidates import stage_stem, verified_route, reconstruction_profile, intermediate_step_name

ROOT = Path(__file__).resolve().parents[2]

BUNDLE = ROOT / 'model/final_detection_model'

EVIDENCE = ROOT / 'results/current_model'

DETECTOR = ROOT / 'build/Release/Detector.exe'

PROTOCOL_ID = 'raw-three-class-cad-v10-single-pass'

def resolve_evidence_directory(explicit=None):
    selected = explicit
    active = ROOT/'results/current_model/cad_latest.json'
    if selected is None and active.exists():
        manifest = json.loads(active.read_text(encoding='utf-8'))
        if manifest['protocol_id'] != PROTOCOL_ID:
            raise ValueError('Active CAD evidence uses an obsolete processing protocol')
        selected = ROOT/manifest['evidence_dir']
    selected = Path(selected if selected is not None else EVIDENCE).resolve()
    if not selected.is_relative_to((ROOT/'results').resolve()):
        raise ValueError('Evidence directory must remain under results')
    return selected

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def command(args, log, timeout=None):
    started = time.perf_counter()
    print(subprocess.list2cmdline(list(map(str, args))), flush=True)
    with log.open('w',encoding='utf-8') as output:
        try:
            result = subprocess.run(list(map(str, args)), cwd=ROOT, stdout=output, timeout=timeout,
                                    stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
            status = {'returncode': result.returncode}
        except subprocess.TimeoutExpired:
            output.write(f'\nCAD operation exceeded {timeout} seconds.\n')
            status = {'returncode': 124, 'timeout_seconds': timeout}
    return {**status, 'seconds': time.perf_counter()-started, 'command': list(map(str, args)),
            'log': str(log.relative_to(ROOT))}

def geometry(path):
    from geometry.measure import load_step
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    shape = load_step(path)
    counts = {}
    for name, kind in [('faces', TopAbs_FACE), ('edges', TopAbs_EDGE)]:
        items = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, kind, items)
        counts[name] = items.Size()
    return dict(path=str(path.relative_to(ROOT)), sha256=sha256(path), **counts)

def verify_completed_record(record, checkpoint_sha256, detector_sha256=None):
    if record['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('Completed CAD evidence belongs to another checkpoint')
    if detector_sha256 is not None and record.get('detector_sha256') != detector_sha256:
        raise ValueError('Completed CAD evidence belongs to another Detector build')
    for key in ['original', 'rivet_endpoint', 'final']:
        item = record[key]
        if sha256(ROOT/item['path']) != item['sha256']:
            raise ValueError('A completed endpoint was modified: '+key)
    folder = (ROOT/record['final']['path']).parent
    for name, key in [('original.pred.csv', 'original_predictions_sha256'),
                      ('face_mapping.json', 'mapping_sha256'),
                      ('surface_candidates.csv', 'operator_predictions_sha256')]:
        if sha256(folder/name) != record[key]:
            raise ValueError('Completed CAD evidence was modified: '+name)


def transfer_cosmetic(source, removed, initial, count, unchanged):
    from cad.rivets import bounds, face_signature, mapped, match_signatures
    from geometry.measure import load_step

    ids = sorted(initial.loc[initial.pred_label == 2, 'face_id'].astype(int))
    if unchanged or not ids:
        mapping = {i: i for i in ids}
    else:
        original = load_step(source)
        faces = mapped(original)
        signatures = {i: face_signature(faces.FindKey(i)) for i in ids}
        low, high = bounds(original)
        mapping, _ = match_signatures(signatures, load_step(removed), np.linalg.norm(high-low))
    targets = set(mapping.values())
    if set(mapping) != set(ids) or len(targets) != len(ids) or any(i < 1 or i > count for i in targets):
        raise ValueError('Invalid cosmetic face correspondence')
    # The second operator expects a binary selection over the entire retained STEP.
    surface = pd.DataFrame({'face_id': np.arange(1, count+1)})
    surface['pred_label'] = surface.face_id.isin(targets).astype(int)*2
    return mapping, surface


def window_seeds(step, ids, output):
    from cad.rivets import face_signature, mapped
    from geometry.measure import load_step

    faces = mapped(load_step(step))
    rows = []
    for i in ids:
        sig = face_signature(faces.FindKey(i))
        rows.append((i, sig['area'], *sig['center']))
    pd.DataFrame(rows, columns=['id','area','centerX','centerY','centerZ']).to_csv(output, index=False)


def run_cad(only=None, cad_subdir='cad', force=False):
    manifest, _, test = load_bundle(BUNDLE)
    selected = [name for name in sorted(test.model_name.unique()) if only is None or stage_stem(name)==only]
    if not selected:
        raise ValueError('No matching aircraft stem')
    output_root=(EVIDENCE/cad_subdir).resolve()
    if not output_root.is_relative_to(EVIDENCE.resolve()):
        raise ValueError('CAD output must remain inside this experiment')
    cached = {}
    for name in selected:
        path = output_root/stage_stem(name)/'record.json'
        if path.exists() and not force:
            record = json.loads(path.read_text(encoding='utf-8'))
            if record.get('protocol_id') != PROTOCOL_ID or record['model_name'] != name:
                raise ValueError('CAD cache uses another aircraft or processing protocol')
            if record.get('complete'):
                verify_completed_record(record, sha256(BUNDLE/manifest['checkpoint']), sha256(DETECTOR))
                if record['original']['sha256'] != manifest['geometry'][name]['sha256']:
                    raise ValueError('Cached geometry differs from the model bundle')
                cached[name] = record
    pending = test[test.model_name.isin(set(selected)-set(cached))]
    if not pending.empty:
        predictions = predict_bundle(BUNDLE, manifest, pending)
    summaries = []
    for name in selected:
        if name in cached:
            summaries.append(cached[name])
            continue
        folder = output_root/stage_stem(name)
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder/'record.json'
        source = (BUNDLE/manifest['geometry'][name]['path']).resolve()
        initial = predictions[predictions.model_name == name].drop(columns=['true_label'])
        pred = folder/'original.pred.csv'
        initial.to_csv(pred, index=False)
        record = dict(model_name=name, model_id=manifest['model_id'],
            protocol_id=PROTOCOL_ID,
            checkpoint_sha256=sha256(BUNDLE/manifest['checkpoint']), original=geometry(source),
            original_predictions_sha256=sha256(pred),
            rivet_candidates=int((initial.pred_label == 1).sum()),
            original_surface_candidates=int((initial.pred_label == 2).sum()),
            route=verified_route(stage_stem(name)), reconstruction_profile=reconstruction_profile(stage_stem(name)),
            prediction_policy='one original graph, softmax argmax, geometric label transfer',
            detector_sha256=sha256(DETECTOR), operations=[])
        save(record_path, record)
        removed = folder/intermediate_step_name(stage_stem(name))
        if record['rivet_candidates']:
            op = command([DETECTOR, '--remove-predicted-rivets', source, pred, removed], folder/'rivet.log')
            record['operations'].append(op)
            if op['returncode'] or not removed.exists():
                record['rivet_failure'] = True
                record['rivet_outcome'] = 'rolled_back'
                record['remaining_selected_rivet_faces'] = record['rivet_candidates']
                shutil.copy2(source, removed)
            else:
                log = (folder/'rivet.log').read_text(encoding='utf-8', errors='replace')
                residual = re.search(r'Remaining selected rivet faces:\s*(\d+)', log)
                if residual is None:
                    raise RuntimeError('Detector did not report the remaining rivet faces')
                record['remaining_selected_rivet_faces'] = int(residual.group(1))
                record['rivet_outcome'] = 'partial' if int(residual.group(1)) else 'complete'
                from cad.rivet_validation import validate_rivet_endpoint
                try:
                    validation = validate_rivet_endpoint(source, removed, pred)
                except Exception as error:
                    validation = dict(accepted=False, error=str(error))
                save(folder/'rivet_validation.json', validation)
                record['rivet_validation'] = str((folder/'rivet_validation.json').relative_to(ROOT))
                if not validation['accepted']:
                    record['candidate_remaining_selected_rivet_faces'] = record['remaining_selected_rivet_faces']
                    record['rivet_failure'] = True
                    record['rivet_outcome'] = 'rolled_back'
                    record['remaining_selected_rivet_faces'] = record['rivet_candidates']
                    record['rivet_rollback_reason'] = 'STEP endpoint failed geometry/scope validation'
                    shutil.copy2(source, removed)
                else:
                    remaining = len(validation['remaining_selected_face_ids'])
                    record['remaining_selected_rivet_faces'] = remaining
                    record['rivet_outcome'] = 'partial' if remaining else 'complete'
        else:
            record['rivet_outcome'] = 'no_candidates'
            shutil.copy2(source, removed)
        record['rivet_endpoint'] = geometry(removed)
        candidate, final = folder/'surface_candidate.step', folder/'final.step'
        try:
            mapping, surface = transfer_cosmetic(source, removed, initial, record['rivet_endpoint']['faces'],
                                                 record['original']['sha256'] == record['rivet_endpoint']['sha256'])
        except ValueError as error:
            record['mapping_error'] = str(error)
            save(record_path, record)
            raise
        mapping_path = folder/'face_mapping.json'
        save(mapping_path, mapping)
        record['mapping_sha256'] = sha256(mapping_path)
        record['surface_candidates'] = len(mapping)
        operator_pred = folder/'surface_candidates.csv'
        surface.to_csv(operator_pred,index=False)
        record['operator_candidates'] = len(mapping)
        record['operator_predictions_sha256'] = sha256(operator_pred)
        if record['operator_candidates']:
            flag = {'embedded': '--rebuild-embedded-window-hosts',
                    'invalid-host': '--rebuild-invalid-surface-hosts',
                    'split': '--rebuild-split-window-skins',
                    'generic': '--remove-predicted-surface-features'}[record['route']]
            args = [DETECTOR, flag, removed, operator_pred, candidate]
            if record['route'] == 'embedded':
                args.append(record['reconstruction_profile'])
            succeeded = False
            partition = None
            if record['route'] == 'generic':
                op = command([sys.executable, ROOT/'python/main.py', 'remove-surface-partitions',
                    removed, operator_pred, candidate, '--allow-partial',
                    '--record', folder/'partition_removal.json'],
                    folder/'surface_partition.log')
                record['operations'].append(op)
                succeeded = op['returncode'] == 0 and candidate.exists()
                if succeeded:
                    partition = json.loads((folder/'partition_removal.json').read_text())
            if not succeeded:
                op = command(args, folder/'surface.log', timeout=180 if record['route'] == 'generic' else None)
                record['operations'].append(op)
                if 'timeout_seconds' in op:
                    record['surface_rollback_reason'] = 'Native fallback timed out'
                succeeded = op['returncode'] == 0 and candidate.exists()
            if succeeded and record['route'] == 'split':
                features = folder/'window_seeds.csv'
                window_seeds(removed, mapping.values(), features)
                bridged = folder/'bridged.step'
                op = command([sys.executable, ROOT/'python/main.py', 'complete-windows',
                              candidate, bridged, '--detector', DETECTOR,
                              '--source-features',features,'--source-predictions',operator_pred],
                             folder/'bridge.log')
                record['operations'].append(op)
                succeeded = op['returncode'] == 0 and bridged.exists()
                candidate = bridged
            if succeeded:
                from cad.cosmetic_validation import validate_cosmetic_endpoint
                try:
                    validation = validate_cosmetic_endpoint(removed, candidate, operator_pred, partition)
                except Exception as error:
                    validation = dict(accepted=False, error=str(error))
                save(folder/'surface_validation.json', validation)
                record['surface_validation'] = str((folder/'surface_validation.json').relative_to(ROOT))
                if not validation['accepted']:
                    record['surface_rollback_reason'] = 'STEP endpoint failed cosmetic geometry/scope validation'
                    succeeded = False
            record['surface_operation_succeeded'] = succeeded
            shutil.copy2(candidate if succeeded else removed, final)
        else:
            record['surface_operation_succeeded'] = None
            shutil.copy2(removed, final)
        record['final'] = geometry(final)
        record['complete'] = True
        save(record_path, record)
        summaries.append(record)
        if only is None:
            save(output_root/'summary.json', summaries)
        print('COMPLETE', name, record['original']['faces'], record['final']['faces'], flush=True)
    if only is None:
        save(output_root/'summary.json', summaries)

def run_mesh():
    records = json.loads((EVIDENCE/'cad/summary.json').read_text(encoding='utf-8'))
    for record in records:
        for stage, key in [('original', 'original'), ('simplified', 'final')]:
            output = EVIDENCE/'mesh'/f'{stage_stem(record["model_name"])}_{stage}.json'
            if output.exists():
                previous = json.loads(output.read_text())
                if previous.get('step_sha256') != record[key]['sha256']:
                    raise ValueError('Mesh cache does not match current endpoint')
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            op = command([sys.executable, ROOT/'python/main.py', 'mesh', ROOT/record[key]['path'],
                          '--relative-deflection', '.0005', '--angular-deflection-rad', '.5',
                          '--repeats', '5', '--output', output], output.with_suffix('.log'))
            if op['returncode']:
                raise RuntimeError(f'Mesh failed: {output}')
            data = json.loads(output.read_text(encoding='utf-8'))
            data.update(step_sha256=record[key]['sha256'], checkpoint_sha256=record['checkpoint_sha256'])
            save(output, data)


def main():
    global EVIDENCE, DETECTOR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['cad', 'mesh'], required=True)
    parser.add_argument('--only', help='Run one aircraft stem into an isolated CAD subdirectory')
    parser.add_argument('--cad-subdir', default='cad')
    parser.add_argument('--evidence-dir',type=Path)
    parser.add_argument('--detector',type=Path,default=DETECTOR)
    parser.add_argument('--force',action='store_true',help='Regenerate an explicitly selected CAD case')
    args = parser.parse_args()
    EVIDENCE = resolve_evidence_directory(args.evidence_dir)
    DETECTOR = args.detector.resolve()
    if args.force and not args.only:
        raise ValueError('--force requires one explicit aircraft stem')
    run_cad(args.only, args.cad_subdir,args.force) if args.stage == 'cad' else run_mesh()
