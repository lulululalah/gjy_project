"""Verify follow-up artifacts and aggregate repeatability without selecting runs."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'work/jcde_revision_20261213/stage1_baselines'))
from recognition.predict import compute_metrics, validate_predictions
from recognition.train_scratch import fit_normalization, fit_surface_area_scale, state_hash
from recognition.model import create_model
from run_stage1_baselines import MLP46D, StandardGNN4L


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def dispersion(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(values.mean()),
                sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                minimum=float(values.min()), maximum=float(values.max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    protocol_path = OUT / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    for name, digest in {**protocol['inputs'], **protocol['sources']}.items():
        assert sha(ROOT / name) == digest, name
    train = pd.read_csv(ROOT / 'data/splits/train.csv')
    test = pd.read_csv(ROOT / 'data/splits/test.csv')
    corpus = pd.concat([train, test], ignore_index=True)
    manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf-8'))
    groups = {r['model_name']: r['group_id'] for r in manifest['models']}
    scope = {r['key']: r for r in json.loads((OUT / 'scope_evaluation/summary.json').read_text(encoding='utf-8'))['models']}
    extra_path = OUT / 'scope_evaluation_extra/summary.json'
    if extra_path.exists():
        scope.update({r['key']: r for r in json.loads(extra_path.read_text(encoding='utf-8'))['models']})
    completed, pending = {}, []
    preprocessing_cache, initial_state_cache = {}, {}
    for job in protocol['jobs']:
        if job['split'] != 'fixed':
            continue
        tag = job['tag']
        folder = OUT / 'training' / tag
        if not (folder / 'complete.json').exists():
            pending.append(tag)
            continue
        done = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
        assert done['status'] == 'COMPLETED'
        assert done['protocol_sha256'] == sha(protocol_path)
        for name, digest in done['outputs'].items():
            assert sha(folder / name) == digest, (tag, name)
        spec = json.loads((folder / 'run_spec.json').read_text(encoding='utf-8'))
        assert done['job'] == spec['job']
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        history = pd.read_csv(folder / 'history.csv')
        actual_train = corpus[corpus.model_name.isin(spec['train_models'])].reset_index(drop=True)
        actual_test = corpus[corpus.model_name.isin(spec['test_models'])].reset_index(drop=True)
        assert not set(actual_train.model_name).intersection(actual_test.model_name)
        assert not {groups[n] for n in spec['train_models']}.intersection(groups[n] for n in spec['test_models'])
        assert len(actual_train) == spec['train_faces'] and len(actual_test) == spec['test_faces']
        if job['split'] == 'fixed':
            assert set(actual_train.model_name) == set(train.model_name)
            assert set(actual_test.model_name) == set(test.model_name)
        partition_key = tuple(spec['train_models'])
        if partition_key not in preprocessing_cache:
            preprocessing_cache[partition_key] = (fit_normalization(actual_train, window_structure=False),
                                                   fit_surface_area_scale(actual_train, .99))
        expected_norm, expected_area_scale = preprocessing_cache[partition_key]
        with np.load(folder / 'stats.npz', allow_pickle=True) as stored:
            for key in ['mean', 'std', 'edge_mean', 'edge_std', 'feature_cols', 'edge_attr_cols']:
                np.testing.assert_array_equal(stored[key], expected_norm[key], err_msg=f'{tag}: {key}')
        assert spec['configuration']['surface_area_scale'] == expected_area_scale
        counts = torch.from_numpy(np.bincount(actual_train.label.to_numpy(), minlength=3)).float().clamp(min=1)
        expected_weights = torch.sqrt(counts.sum() / (3 * counts)).clamp(max=5)
        expected_weights /= expected_weights.mean()
        if job.get('loss_variant') == 'no_class_weights':
            expected_weights = torch.ones(3)
        np.testing.assert_array_equal(spec['weights'], expected_weights.tolist())
        initial_key = (job['model'], job['seed'], tuple(expected_norm['feature_cols']))
        if initial_key not in initial_state_cache:
            torch.manual_seed(job['seed'])
            if job['model'] == 'nnconv':
                model = create_model(expected_norm, spec['configuration'])
            elif job['model'] == 'gatv2':
                model = StandardGNN4L('gatv2', 46, 64, 4, 192, .1)
            else:
                model = MLP46D(46, 64, 4, 192, .1)
            initial_state_cache[initial_key] = state_hash(model)
            del model
        assert initial_state_cache[initial_key] == done['initial_state_sha256'] == spec['initial_state_sha256']
        epochs = spec['configuration']['epochs']
        assert history.epoch.tolist() == list(range(1, epochs + 1))
        assert (history.supervised_faces == len(actual_train)).all()
        assert history.updates.tolist() == (history.epoch * spec['steps_per_epoch']).tolist()
        assert done['updates'] == spec['target_updates'] == int(history.updates.iloc[-1])
        assert np.isfinite(history[['loss', 'seconds', 'learning_rate']].to_numpy()).all()
        pred = pd.read_csv(folder / 'predictions.csv')
        validate_predictions(actual_test, pred)
        _, calculated = compute_metrics(pred.true_label, pred.pred_label)
        assert calculated['confusion'] == metrics['summary']['confusion']
        if tag in scope:
            assert calculated['confusion'] == scope[tag]['original_benchmark']['summary']['confusion']
            original = pred.sort_values(['model_name', 'face_id'])
            with np.load(OUT / 'scope_evaluation_extra/per_case' / (tag + '.npz')) as z:
                assert int(z['offsets'][25]) == len(test)
                np.testing.assert_array_equal(z['truth'][:len(test)], original.true_label.to_numpy())
                np.testing.assert_array_equal(z['prediction'][:len(test)], original.pred_label.to_numpy())
        completed[tag] = dict(job=spec['job'], original_benchmark=calculated,
            common_rivet=scope.get(tag, {}).get('rivet'),
            updates=done['updates'], training_faces_per_epoch=len(actual_train), epochs=epochs,
            optimization_seconds=float(history.seconds.iloc[-1]),
            initial_state_sha256=done['initial_state_sha256'],
            complete_sha256=sha(folder / 'complete.json'))
    seeds = {}
    for model, baseline in [('nnconv', 'nnconv_frozen'), ('gatv2', 'gatv2_4l'), ('mlp', 'mlp_46d')]:
        rows = [dict(seed=123, cosmetic_f1=scope[baseline]['cosmetic']['f1'],
                     common_rivet_f1=scope[baseline]['rivet']['f1'])]
        for seed in [456, 789]:
            tag = f'{model}_seed{seed}'
            if tag in completed:
                item = completed[tag]
                rows.append(dict(seed=seed, cosmetic_f1=item['original_benchmark']['surface_feature_f1'],
                    common_rivet_f1=item['common_rivet']['f1'] if item['common_rivet'] else None))
        seeds[model] = dict(runs=rows, cosmetic_f1=dispersion([r['cosmetic_f1'] for r in rows]))
        if all(r['common_rivet_f1'] is not None for r in rows):
            seeds[model]['common_rivet_f1'] = dispersion([r['common_rivet_f1'] for r in rows])
    all_extra = [j['tag'] for j in protocol['jobs'] if j['split'] == 'fixed']
    assert len(all_extra) == 10
    assert all_extra == json.loads((OUT / 'scope_amendment.json').read_text(encoding='utf-8'))['effective_jobs']
    missing_scope = [tag for tag in all_extra if tag not in scope]
    status = 'COMPLETED' if not pending and not missing_scope else 'IN_PROGRESS'
    result = dict(status=status, protocol_sha256=sha(protocol_path),
        pending_jobs=pending, pending_common_rivet_evaluations=missing_scope,
        runs=completed, three_seed=seeds,
        interpretation='Variation across initialisations on a single development split.',
        denominator_policy='All fixed-split methods use common rivet labels and the same original cosmetic benchmark.')
    save(OUT / 'recognition_aggregate.json', result)
    print(status, 'verified_runs', len(completed), 'pending', len(pending))
    if not args.partial:
        assert status == 'COMPLETED', (pending, missing_scope)


if __name__ == '__main__':
    main()
