"""Supervised three-class training from random weights and freshly fitted statistics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from recognition.graph import (
    EDGE_ATTR_COLS, backward_graph_batch, build_feature_frame, build_graph,
    collect_edge_attr_matrix, compute_class_weights, infer_feature_columns,
)
from recognition.model import categorical_loss, create_model, evaluate, save_json
from recognition.predict import sha256, validate_datasets, load_bundle
from recognition.train import CONFIG, ROOT, ACTIVE


SCRATCH_CONFIG = {
    **CONFIG, 'encoder_lr': .001, 'head_lr': .001,
    'frozen_encoder_epochs': 0, 'distillation_loss_weight': 0.,
    'supervised_loss_weight': 1.,
    'background_surface_penalty': 0., 'host_surface_penalty': 0.,
    'surface_area_penalty': 2., 'large_surface_area_only': True,
    'surface_area_quantile': .99,
    'preserve_local_geometry': False,
}


def legacy_training_names(manifest, training_names):
    training_names = set(training_names)
    origins = {r['model_name']: r.get('origin') for r in manifest.get('models', [])
               if r['model_name'] in training_names}
    known = {'added75', 'legacy25', 'replacement'}
    if (set(origins) != training_names or not set(origins.values()).issubset(known)
            or 'legacy25' not in origins.values()
            or not set(origins.values()).intersection(known - {'legacy25'})):
        raise ValueError('Weighted training requires explicit known origins and both legacy and nonlegacy training models')
    return sorted(name for name, origin in origins.items() if origin == 'legacy25')


def fit_normalization(train, window_structure=False):
    """Fit all standardisation statistics on the training partition only."""
    columns = infer_feature_columns(train)
    if window_structure:
        from recognition.window_features import STRUCTURE_FEATURE_COLS
        columns = columns + STRUCTURE_FEATURE_COLS
    features = pd.concat([
        build_feature_frame(group.reset_index(drop=True), columns)[0]
        for _, group in train.groupby('graph_id', sort=True)
    ], ignore_index=True)
    values = features.to_numpy(dtype=np.float64)
    edges = collect_edge_attr_matrix(train, columns)
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(edges).all():
        raise ValueError('Training attributes must be nonempty and finite')
    return dict(
        mean=values.mean(axis=0), std=values.std(axis=0) + 1e-6,
        edge_mean=edges.mean(axis=0) if len(edges) else np.zeros(len(EDGE_ATTR_COLS)),
        edge_std=edges.std(axis=0) + 1e-6 if len(edges) else np.ones(len(EDGE_ATTR_COLS)),
        feature_cols=np.asarray(columns), edge_attr_cols=np.asarray(EDGE_ATTR_COLS),
    )


def build_graphs(frame, normalization, edge_direction='legacy'):
    return [build_graph(
        group.reset_index(drop=True), normalization['mean'], normalization['std'],
        normalization['edge_mean'], normalization['edge_std'],
        normalization['feature_cols'].tolist(), edge_direction=edge_direction,
    ) for _, group in frame.groupby('graph_id', sort=True)]


def fit_surface_area_scale(train, quantile=.95):
    """Set the loss scale from labelled training surfaces, before evaluation."""
    if not 0. < quantile < 1.:
        raise ValueError('Surface area quantile must be between zero and one')
    surfaces = train.loc[train.label == 2]
    areas = surfaces.area.abs().to_numpy() * surfaces.normalizationScale.to_numpy() ** 2
    if not len(areas) or not np.isfinite(areas).all() or (areas <= 0.).any():
        raise ValueError('Surface area scale requires positive finite training surface areas')
    return float(np.quantile(areas, quantile))


def synchronise(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def state_hash(model):
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_random_model(graphs, normalization, output, device, config):
    if config['epochs'] <= 0:
        raise ValueError('Training requires a positive epoch count')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    model = create_model(normalization, config).to(device)
    initial_hash = state_hash(model)
    torch.save(model.state_dict(), output/'initial_random_model.pth')
    weights = compute_class_weights(graphs, 3, 5.).to(device)
    generator = torch.Generator().manual_seed(config['seed'])
    if config.get('local_only', False):
        from recognition.local import BalancedLocalBatchSampler
        sample_weights = None
        if config.get('legacy_sampling_weight', 1.) != 1.:
            legacy = set(config['legacy_training_models'])
            sample_weights = [config['legacy_sampling_weight'] if graph.model_name in legacy else 1.
                              for graph in graphs]
        loader = DataLoader(graphs, batch_sampler=BalancedLocalBatchSampler(
            graphs, config['batch_size'], generator, sample_weights=sample_weights))
    else:
        loader = DataLoader(graphs, batch_size=config['batch_size'], shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['head_lr'],
                                  weight_decay=config['weight_decay'])
    history = []
    sampling_history = []
    updates = 0
    synchronise(device)
    start = time.perf_counter()
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        factor = .1 + .45 * (1 + math.cos(math.pi * (epoch - 1) / max(1, config['epochs'] - 1)))
        optimizer.param_groups[0]['lr'] = config['head_lr'] * factor
        total, count_faces = 0., 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, count = backward_graph_batch(
                model, batch, lambda logits, graph: categorical_loss(logits, graph, weights, config),
                device, micro_batch_size=config.get('micro_batch_size', 1),
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'],
                                          error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += loss
            count_faces += count
        synchronise(device)
        mean_loss = total / count_faces
        if not math.isfinite(mean_loss):
            raise ValueError('Non-finite training loss')
        history.append(dict(epoch=epoch, loss=mean_loss, supervised_faces=count_faces,
                            learning_rate=optimizer.param_groups[0]['lr'], optimizer_updates=updates,
                            elapsed_seconds=time.perf_counter() - start))
        if config.get('legacy_sampling_weight', 1.) != 1.:
            sampled = loader.batch_sampler.last_epoch_indices
            by_origin = {'legacy25': dict(patches=0, faces=0, small_feature_faces=0),
                         'added75': dict(patches=0, faces=0, small_feature_faces=0)}
            for index in sampled:
                graph = graphs[index];origin = 'legacy25' if graph.model_name in legacy else 'added75'
                labels = graph.y[graph.target_mask];entry = by_origin[origin]
                entry['patches'] += 1;entry['faces'] += len(labels)
                entry['small_feature_faces'] += int((labels == 2).sum())
            if len(sampled) != len(graphs):
                raise ValueError('Weighted sampler changed the per-epoch patch budget')
            sampling_history.append(dict(epoch=epoch, **by_origin))
        if config.get('local_only', False):
            save_json(output/'status.json', dict(status='TRAINING', epochs=config['epochs'], **history[-1]))
            if epoch % 20 == 0:
                torch.save(model.state_dict(), output/'checkpoint_latest.pth')
                save_json(output/'checkpoint_latest.json', history[-1])
        if epoch == 1 or epoch % 20 == 0 or epoch == config['epochs']:
            print(f'Scratch epoch={epoch}/{config["epochs"]} loss={mean_loss:.6f} '
                  f'updates={updates} elapsed={history[-1]["elapsed_seconds"]:.2f}s', flush=True)
    training_seconds = time.perf_counter() - start
    torch.save(model.state_dict(), output/'model.pth')
    pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
    if sampling_history:
        save_json(output/'sampling_audit.json', dict(
            replacement=True, patches_per_epoch=len(graphs),
            legacy_sampling_weight=config['legacy_sampling_weight'], epochs=sampling_history))
    np.savez_compressed(output/'stats.npz', **normalization,
                        configuration_json=json.dumps(config), model_architecture='three-class-mlp',
                        hidden_dim=config['hidden_dim'], num_layers=config['num_layers'],
                        adapter_dim=config['adapter_dim'], dropout=config['dropout'],
                        encoder_count=1, classifier_outputs=3,
                        encoder_sharing='shared', inference_mode='full', postprocessing='none',
                        aggregation=config.get('aggregation', 'add'),
                        neighbor_gate=config.get('neighbor_gate', False),
                        edge_direction=config.get('edge_direction', 'legacy'),
                        local_only=config.get('local_only', False),
                        preserve_local_geometry=config.get('preserve_local_geometry', False))
    final_hash = state_hash(model)
    if initial_hash == final_hash:
        raise ValueError('Training did not change the initial model state')
    result = dict(
        status='PASS', parameters=sum(p.numel() for p in model.parameters()),
        initialization='random; no torch.load or load_state_dict during training',
        pretrained_weights_loaded=False, teacher_used=False, cached_targets_used=False,
        all_encoder_parameters_trainable=all(p.requires_grad for p in model.encoder.parameters()),
        initial_state_sha256=initial_hash, final_state_sha256=final_hash,
        optimizer_updates=updates, optimization_seconds=training_seconds,
        configuration=config,
        sha256={name: sha256(output/name) for name in ['model.pth', 'stats.npz', 'initial_random_model.pth']},
    )
    save_json(output/'training_complete.json', result)
    del model, optimizer
    return result


def run(output, smoke=False, local=False, local_core_size=20, window_structure=False, data_bundle=None,
        edge_direction='legacy', legacy_sampling_weight=1., validation_only=False,
        preserve_local_geometry=False):
    if not isinstance(preserve_local_geometry, bool):
        raise ValueError('preserve_local_geometry must be a boolean')
    if local and local_core_size < 1:
        raise ValueError('Local core size must be positive')
    if not math.isfinite(legacy_sampling_weight) or legacy_sampling_weight <= 0:
        raise ValueError('Legacy sampling weight must be positive and finite')
    if legacy_sampling_weight != 1. and not local:
        raise ValueError('Legacy sampling weight requires local training')
    output = Path(output).resolve()
    default_dataset = ROOT/'data'
    source = (Path(data_bundle) if data_bundle is not None else
              default_dataset if (default_dataset/'manifest.json').is_file() else ACTIVE).resolve()
    if output == ACTIVE.resolve() or ACTIVE.resolve() in output.parents:
        raise ValueError('Scratch training cannot write inside the official model bundle')
    if output == source or source in output.parents:
        raise ValueError('Training output must be separate from the source data bundle')
    output.mkdir(parents=True, exist_ok=False)
    if edge_direction not in ['legacy', 'neighbor_to_face']:
        raise ValueError('Unsupported edge_direction: ' + str(edge_direction))
    config = {**SCRATCH_CONFIG, 'epochs': 2 if smoke else SCRATCH_CONFIG['epochs'],
              'edge_direction': edge_direction, 'preserve_local_geometry': preserve_local_geometry}
    if window_structure:
        config['window_structure'] = True
    if local:
        local_batch_size = max(1, round(1024 / local_core_size))
        config.update(local_only=True, local_core_size=local_core_size, local_hops=config['num_layers'],
                      batch_size=local_batch_size, micro_batch_size=min(8, local_batch_size))
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    synchronise(device)
    start = time.perf_counter()
    official_present = (ACTIVE/'manifest.json').is_file()
    official_manifest = json.loads((ACTIVE/'manifest.json').read_text(encoding='utf-8')) if official_present else {'input_sha256': {}}
    protected = {name: sha256(ACTIVE/name) for name in official_manifest['input_sha256']}
    if official_present:
        protected['manifest.json'] = sha256(ACTIVE/'manifest.json')
    manifest, train, test = load_bundle(source)
    validation = pd.read_csv(source/manifest['validation_csv']) if manifest.get('validation_csv') else None
    if validation_only and validation is None:
        raise ValueError('Validation-only evaluation requires a validation partition')
    if legacy_sampling_weight != 1.:
        config.update(legacy_sampling_weight=legacy_sampling_weight,
                      legacy_training_models=legacy_training_names(manifest, train.model_name))
    source_manifest_sha256 = sha256(source/'manifest.json')
    train_path, test_path = source/manifest['train_csv'], source/manifest['test_csv']
    preparation_start = time.perf_counter()
    config['surface_area_scale'] = fit_surface_area_scale(train, config['surface_area_quantile'])
    normalization = fit_normalization(train, window_structure=window_structure)
    graphs = build_graphs(train, normalization, edge_direction=edge_direction)
    if local:
        from recognition.local import make_local_graphs
        graphs, inventory = make_local_graphs(graphs, config['local_core_size'], config['local_hops'])
        save_json(output/'local_partition_summary.json', dict(
            core_size=config['local_core_size'], hops=config['local_hops'],
            patches=len(graphs), supervised_faces=len(train), per_aircraft=inventory))
    from recognition.window_features import STRUCTURE_FEATURE_COLS
    expected_features = len(infer_feature_columns(train)) + (len(STRUCTURE_FEATURE_COLS) if window_structure else 0)
    if (len(normalization['feature_cols']), len(normalization['edge_attr_cols'])) != (expected_features, 6):
        raise ValueError('Feature dimensions differ from the requested training schema')
    preparation_seconds = time.perf_counter() - preparation_start
    sources = ['recognition/train_scratch.py', 'recognition/train.py', 'recognition/model.py',
               'recognition/graph.py', 'recognition/predict.py']
    if local:
        sources.append('recognition/local.py')
    if window_structure:
        sources.append('recognition/window_features.py')
    for name in sources:
        path = output/'source_snapshot'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/'python'/name, path)
    protocol = dict(
        experiment='three_class_supervised_from_random_initialisation', smoke=smoke,
        configuration=config, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        versions=dict(python=__import__('sys').version, torch=torch.__version__, numpy=np.__version__),
        training_aircraft=train.model_name.nunique(), training_faces=len(train),
        evaluation_aircraft=test.model_name.nunique(), evaluation_faces=len(test),
        validation_aircraft=validation.model_name.nunique() if validation is not None else 0,
        validation_faces=len(validation) if validation is not None else 0,
        evaluation_scope='validation_only' if validation_only else 'validation_and_test' if validation is not None else 'test_only',
        test_evaluation_enabled=not validation_only and not smoke,
        input_sha256={str(path.relative_to(ROOT)): sha256(path) for path in [train_path, test_path]},
        data_bundle=str(source.relative_to(ROOT)), dataset_manifest_sha256=source_manifest_sha256,
        split_record=manifest.get('split_record'),
        source_sha256={name: sha256(ROOT/'python'/name) for name in sources},
        normalisation='Fitted anew on the selected training partition only; no stored stats or training assets loaded.',
        training='All parameters random; supervised categorical loss; no distillation or encoder freeze.',
        checkpoint='Fixed final epoch; evaluation set is not used for selection or updates.',
        difference_from_official='Fresh random initialization using the explicit dataset split; no official checkpoint used for training.',
        postprocessing='None. Evaluation and decisions use only GNN softmax argmax.',
        local_training=local, training_graphs=len(graphs),
        node_feature_count=len(normalization['feature_cols']), window_structure=window_structure,
        structure_inputs='Label-free connected-group and broad-pair geometry; computed before local extraction.' if window_structure else 'Baseline features.',
        context='Four-hop local neighborhood; no whole-aircraft pooling' if local else 'Whole-aircraft pooling',
        surface_loss='Extra surface false-positive cost only for large background faces; '
                     'zero extra area cost below the train-only surface area 99th percentile. '
                     'Generic background-surface and smooth-component costs disabled. No inference filter.',
        timing='Wall-clock with CUDA synchronisation. Training total starts before CSV loading and ends '
               'after normalization, graph preparation, random initialization, optimization and model export. '
               'Python imports, CAD-to-CSV extraction, annotation and subsequent evaluation are excluded.',
    )
    save_json(output/'protocol.json', protocol)
    print(f'Scratch run: {device}, GPU={protocol["gpu"]}, '
          f'{len(graphs)} training graphs/{len(train)} supervised faces', flush=True)
    training = train_random_model(graphs, normalization, output, device, config)
    synchronise(device)
    total_training_seconds = time.perf_counter() - start
    timing = dict(
        status='TRAINING_COMPLETE', training_total_seconds=total_training_seconds,
        attribute_and_graph_preparation_seconds=preparation_seconds,
        optimization_seconds=training['optimization_seconds'],
        other_loading_initialization_export_and_audit_seconds=(
            total_training_seconds - preparation_seconds - training['optimization_seconds']),
        timer_scope=protocol['timing'], evaluation_seconds=None,
    )
    save_json(output/'timing.json', timing)
    if not smoke:
        evaluation_start = time.perf_counter()
        if validation is not None:
            validation_graphs = build_graphs(validation, normalization, edge_direction=edge_direction)
            evaluate(output, validation_graphs, normalization, manifest, validation, config, device, source,
                     evaluation_name='validation')
        if not validation_only:
            test_graphs = build_graphs(test, normalization, edge_direction=edge_direction)
            evaluate(output, test_graphs, normalization, manifest, test, config, device, source)
        synchronise(device)
        timing['evaluation_seconds'] = time.perf_counter() - evaluation_start
    changed = [name for name, expected in protected.items() if sha256(ACTIVE/name) != expected]
    if (ACTIVE/'manifest.json').is_file() != official_present:
        raise ValueError('Official bundle presence changed during scratch training')
    if changed:
        raise ValueError(f'Official bundle changed during scratch training: {changed}')
    if sha256(source/'manifest.json') != source_manifest_sha256:
        raise ValueError('Source dataset manifest changed during training')
    for name, expected in manifest['input_sha256'].items():
        if sha256(source/name) != expected:
            raise ValueError(f'Source data changed during training: {name}')
    timing['status'] = 'PASS'
    save_json(output/'timing.json', timing)
    save_json(output/'complete.json', dict(
        status='PASS', smoke=smoke, timing=timing, official_bundle_unchanged=True,
        evaluation_scope=protocol['evaluation_scope'],test_evaluation_performed=not smoke and not validation_only,
        checkpoint_sha256=sha256(output/'model.pth'), stats_sha256=sha256(output/'stats.npz'),
    ))
    if local:
        save_json(output/'status.json', dict(status='COMPLETE', epochs=config['epochs'], timing=timing))
    print(json.dumps(timing, ensure_ascii=False), flush=True)
