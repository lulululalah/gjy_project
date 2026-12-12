"""Exchange whole aircraft between train/test without changing face attributes or labels."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from recognition.predict import load_bundle, sha256, validate_datasets
from dataset.csv_io import exchange_csv_bytes

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT/'model/final_detection_model'


def swap_aircraft(train, test, incoming, seed=123, outgoing=None):
    validate_datasets(train, test)
    if incoming not in set(test.model_name):
        raise ValueError('Incoming aircraft must be in the original test partition')
    if outgoing is None:
        outgoing = str(np.random.default_rng(seed).permutation(sorted(train.model_name.unique()))[0])
    elif outgoing not in set(train.model_name):
        raise ValueError('Outgoing aircraft must be in the original training partition')
    new_train = pd.concat([train[train.model_name.ne(outgoing)], test[test.model_name.eq(incoming)]], ignore_index=True)
    new_test = pd.concat([test[test.model_name.ne(incoming)], train[train.model_name.eq(outgoing)]], ignore_index=True)
    frames = []
    for frame in [new_train, new_test]:
        graph_ids = {name: index for index, name in enumerate(sorted(frame.model_name.unique()))}
        frame['graph_id'] = frame.model_name.map(graph_ids).astype(int)
        frames.append(frame.sort_values(['graph_id', 'id']).reset_index(drop=True))
    validate_datasets(*frames)
    if len(frames[0])+len(frames[1]) != len(train)+len(test):
        raise ValueError('Aircraft swap changed the total face count')
    return frames[0], frames[1], outgoing


def prepare_swap(output, incoming='Airplane body_wing_rivets.step', seed=123,
                 outgoing=None, selection_reason=None, model_id=None):
    output = Path(output).resolve()
    if output == ACTIVE.resolve() or ACTIVE.resolve() in output.parents:
        raise ValueError('Dataset swap must not overwrite the official model')
    original, train, test = load_bundle(ACTIVE)
    explicit_outgoing = outgoing is not None
    new_train, new_test, outgoing = swap_aircraft(train, test, incoming, seed, outgoing=outgoing)
    train_bytes, test_bytes, byte_outgoing = exchange_csv_bytes(
        (ACTIVE/original['train_csv']).read_bytes(), (ACTIVE/original['test_csv']).read_bytes(),
        incoming, seed=seed, outgoing=outgoing)
    if byte_outgoing != outgoing:
        raise ValueError('Byte-preserving exchange selected a different aircraft')
    geometry = {}
    for name in sorted(new_test.model_name.unique()):
        step = ((ACTIVE/original['geometry'][name]['path']).resolve() if name in original['geometry']
                else ROOT/'data/plane_model/after_two'/name)
        if not step.is_file():
            raise FileNotFoundError(step)
        geometry[name] = dict(path=os.path.relpath(step, output), sha256=sha256(step))
    selection = (selection_reason or 'Explicit outgoing aircraft; no recognition scores used.') if explicit_outgoing else (
        f'First aircraft in seed{seed} permutation of sorted original training names; no recognition scores used.')
    record = dict(seed=seed, selection=selection, outgoing_explicit=explicit_outgoing,
        incoming_training_aircraft=incoming, outgoing_test_aircraft=outgoing,
        training_names=sorted(new_train.model_name.unique()), test_names=sorted(new_test.model_name.unique()),
        source_train_sha256=sha256(ACTIVE/original['train_csv']),
        source_test_sha256=sha256(ACTIVE/original['test_csv']),
        preparation_source_sha256=sha256(Path(__file__)),
        labels_changed=False, face_attributes_changed=False, graph_ids_reassigned=True,
        csv_serialization='Original field bytes retained; unused diagnostic columns aligned by name.',
        training_initialization='Must start randomly; the old formal weights have seen the outgoing test aircraft.',
        incoming_evaluation_scope='Training case; not part of the eight unseen test aircraft.')
    output.mkdir(parents=True, exist_ok=False)
    (output/'train_17_models.csv').write_bytes(train_bytes)
    (output/'test_8_models.csv').write_bytes(test_bytes)
    (output/'split_record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    manifest = dict(schema_version=1, status='DATASET_ONLY', model_id=model_id or f'gnn_local20_airplane_body_swap_seed{seed}',
        model_architecture='three-class-mlp', encoder_sharing='shared', decision='argmax',
        training_method='supervised_local_from_scratch', postprocessing='none',
        train_csv='train_17_models.csv', test_csv='test_8_models.csv',
        train_faces=len(new_train), test_faces=len(new_test), train_aircraft=new_train.model_name.nunique(),
        test_aircraft=new_test.model_name.nunique(), geometry=geometry, split_record='split_record.json',
        training_case_aircraft=[incoming],
        input_sha256={name:sha256(output/name) for name in ['train_17_models.csv','test_8_models.csv','split_record.json']})
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    load_bundle(output)
    return record, manifest
