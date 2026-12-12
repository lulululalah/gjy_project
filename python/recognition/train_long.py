"""Time-budgeted random-initialized GNN training with restartable checkpoints."""

import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from recognition.graph import backward_graph_batch, compute_class_weights
from recognition.model import categorical_loss, create_model, evaluate
from recognition.predict import compute_metrics, sha256, validate_datasets
from recognition.train_scratch import (
    ACTIVE, ROOT, SCRATCH_CONFIG, build_graphs, fit_normalization,
    fit_surface_area_scale, state_hash, synchronise,
)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def atomic_torch_save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


@contextmanager
def training_lock(output):
    with (output/'.training.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def checkpoint_state(model, optimizer, generator, epoch, updates, seconds, config, inputs, budget):
    numpy_rng = np.random.get_state()
    return dict(
        model=model.state_dict(), optimizer=optimizer.state_dict(),
        epoch=epoch, updates=updates, optimization_seconds=seconds,
        configuration=config, input_sha256=inputs, budget_seconds=budget,
        python_rng=random.getstate(), numpy_rng=(numpy_rng[0], numpy_rng[1].tolist(),
            numpy_rng[2], numpy_rng[3], numpy_rng[4]),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        loader_rng=generator.get_state(),
    )


def restore_checkpoint(state, model, optimizer, generator, config, inputs):
    if state['configuration'] != config or state['input_sha256'] != inputs:
        raise ValueError('Resume configuration or input hashes differ from the saved run')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    name, values, index, has_gauss, cached_gauss = state['numpy_rng']
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), index, has_gauss, cached_gauss))
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng']:
        if not torch.cuda.is_available():
            raise ValueError('A CUDA training checkpoint requires CUDA to resume')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
    generator.set_state(state['loader_rng'].cpu())


def raw_metrics(model, graphs, device):
    model.eval()
    truth, labels = [], []
    aircraft = []
    with torch.no_grad():
        for graph in graphs:
            prediction = model(graph.clone().to(device)).argmax(1).cpu().numpy()
            target = graph.y.cpu().numpy()
            classes, summary = compute_metrics(target, prediction)
            aircraft.append(dict(model_name=graph.model_name, classes=classes, **summary))
            truth.extend(target.tolist())
            labels.extend(prediction.tolist())
    classes, summary = compute_metrics(truth, labels)
    return dict(classes=classes, per_aircraft=aircraft, **summary)


def trim_history(path, epoch):
    if path.exists():
        history = pd.read_csv(path)
        history.loc[history.epoch <= epoch].to_csv(path, index=False)


def train_for_budget(graphs, test_graphs, normalization, output, config, inputs,
                     budget_seconds, device, resume_state=None,
                     checkpoint_seconds=900., evaluation_seconds=1800.):
    if not math.isfinite(budget_seconds) or budget_seconds <= 0.:
        raise ValueError('Optimization budget must be finite and positive')
    if min(checkpoint_seconds, evaluation_seconds) <= 0.:
        raise ValueError('Checkpoint and evaluation intervals must be positive')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    model = create_model(normalization, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['head_lr'],
                                  weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(graphs, batch_size=config['batch_size'], shuffle=True, generator=generator)
    weights = compute_class_weights(graphs, 3, 5.).to(device)
    epoch, updates, elapsed = 0, 0, 0.
    initial_hash = state_hash(model)
    if resume_state is not None:
        if resume_state['budget_seconds'] != budget_seconds:
            raise ValueError('Resume budget differs from the saved run')
        restore_checkpoint(resume_state, model, optimizer, generator, config, inputs)
        epoch, updates = resume_state['epoch'], resume_state['updates']
        elapsed = resume_state['optimization_seconds']
        trim_history(output/'training_history.csv', epoch)
        trim_history(output/'evaluation_history.csv', epoch)
    else:
        atomic_torch_save(output/'initial_random_model.pth', model.state_dict())
    next_checkpoint = (int(elapsed // checkpoint_seconds) + 1) * checkpoint_seconds
    next_evaluation = (int(elapsed // evaluation_seconds) + 1) * evaluation_seconds
    fields = ['epoch', 'loss', 'supervised_faces', 'learning_rate', 'optimizer_updates', 'optimization_seconds']
    history_path = output/'training_history.csv'
    existed = history_path.exists()
    with history_path.open('a', newline='', encoding='utf-8') as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fields)
        if not existed:
            writer.writeheader()
        while elapsed < budget_seconds:
            model.train()
            factor = .1 + .45 * (1 + math.cos(math.pi * min(elapsed / budget_seconds, 1.)))
            optimizer.param_groups[0]['lr'] = config['head_lr'] * factor
            synchronise(device)
            started = time.perf_counter()
            total, count_faces = 0., 0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss, count = backward_graph_batch(
                    model, batch, lambda logits, graph: categorical_loss(logits, graph, weights, config),
                    device, micro_batch_size=1)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'],
                                              error_if_nonfinite=True)
                optimizer.step()
                total += loss
                count_faces += count
                updates += 1
            synchronise(device)
            elapsed += time.perf_counter() - started
            epoch += 1
            mean_loss = total / count_faces
            if not math.isfinite(mean_loss):
                raise ValueError('Non-finite training loss')
            row = dict(epoch=epoch, loss=mean_loss, supervised_faces=count_faces,
                       learning_rate=optimizer.param_groups[0]['lr'],
                       optimizer_updates=updates, optimization_seconds=elapsed)
            writer.writerow(row)
            if epoch == 1 or epoch % 20 == 0 or elapsed >= budget_seconds:
                history_file.flush()
                atomic_json(output/'status.json', dict(
                    status='TRAINING', updated_utc=datetime.now(timezone.utc).isoformat(),
                    budget_seconds=budget_seconds, progress=elapsed / budget_seconds, **row))
                print(f'Long GNN epoch={epoch} loss={mean_loss:.6f} '
                      f'optimization={elapsed:.1f}/{budget_seconds:.0f}s updates={updates}', flush=True)
            if epoch == 1 or elapsed >= next_checkpoint or elapsed >= budget_seconds:
                history_file.flush()
                atomic_torch_save(output/'latest_resume.pt', checkpoint_state(
                    model, optimizer, generator, epoch, updates, elapsed, config, inputs, budget_seconds))
                atomic_torch_save(output/'model.pth', model.state_dict())
                next_checkpoint = (int(elapsed // checkpoint_seconds) + 1) * checkpoint_seconds
            if elapsed >= next_evaluation:
                metrics = raw_metrics(model, test_graphs, device)
                training_metrics = raw_metrics(model, graphs, device)
                metrics.update(epoch=epoch, optimization_seconds=elapsed, postprocessing=False)
                metrics['training'] = training_metrics
                atomic_json(output/f'checkpoints/epoch_{epoch:06d}_metrics.json', metrics)
                atomic_torch_save(output/f'checkpoints/epoch_{epoch:06d}.pth', model.state_dict())
                validation = output/'evaluation_history.csv'
                flat = dict(epoch=epoch, optimization_seconds=elapsed, accuracy=metrics['accuracy'],
                            train_surface_precision=training_metrics['classes'][2]['precision'],
                            train_surface_recall=training_metrics['classes'][2]['recall'],
                            rivet_precision=metrics['classes'][1]['precision'],
                            rivet_recall=metrics['classes'][1]['recall'],
                            surface_precision=metrics['classes'][2]['precision'],
                            surface_recall=metrics['classes'][2]['recall'],
                            surface_f1=metrics['classes'][2]['f1'])
                exists = validation.exists()
                with validation.open('a', newline='', encoding='utf-8') as handle:
                    evaluation_writer = csv.DictWriter(handle, fieldnames=list(flat))
                    if not exists:
                        evaluation_writer.writeheader()
                    evaluation_writer.writerow(flat)
                next_evaluation = (int(elapsed // evaluation_seconds) + 1) * evaluation_seconds
    return dict(epochs=epoch, optimizer_updates=updates, optimization_seconds=elapsed,
                parameters=sum(p.numel() for p in model.parameters()),
                initial_state_sha256=initial_hash, final_state_sha256=state_hash(model))


def run(output, hours=None, resume=False, data_bundle=None):
    output = Path(output).resolve()
    if output == ACTIVE.resolve() or ACTIVE.resolve() in output.parents:
        raise ValueError('Long training cannot write inside the official model bundle')
    if not resume and (hours is None or not math.isfinite(hours) or hours <= 0.):
        raise ValueError('Training hours must be finite and positive')
    if resume:
        if (output/'complete.json').exists():
            raise ValueError('This long training run is already complete')
        protocol = json.loads((output/'protocol.json').read_text(encoding='utf-8'))
        if hours is not None and hours != protocol['budget_hours']:
            raise ValueError('Resume hours differ from the saved budget')
        hours = protocol['budget_hours']
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/'checkpoints').mkdir()
        protocol = None
    with training_lock(output):
        atomic_json(output/'status.json', dict(
            status='RESUMING' if resume else 'PREPARING', budget_hours=hours))
        try:
            return run_locked(output, hours, resume, protocol, data_bundle=data_bundle)
        except Exception as error:
            atomic_json(output/'status.json', dict(status='FAILED', error=str(error),
                        updated_utc=datetime.now(timezone.utc).isoformat()))
            raise


def run_locked(output, hours, resume, protocol, data_bundle=None):
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    started = time.perf_counter()
    from recognition.predict import load_bundle
    official = json.loads((ACTIVE/'manifest.json').read_text(encoding='utf-8'))
    protected = {name: sha256(ACTIVE/name) for name in official['input_sha256']}
    default = ROOT/'data' if (ROOT/'data/manifest.json').is_file() else ACTIVE
    source = Path(data_bundle or (protocol or {}).get('data_bundle', default)).resolve()
    if output == source or source in output.parents:
        raise ValueError('Training output must be separate from its dataset')
    manifest, train, test = load_bundle(source)
    dataset_manifest_sha = sha256(source/'manifest.json')
    validation = pd.read_csv(source/manifest['validation_csv']) if manifest.get('validation_csv') else None
    inputs = {str(source/path): digest for path,digest in manifest['input_sha256'].items()}
    if resume:
        if protocol.get('dataset_manifest_sha256',dataset_manifest_sha)!=dataset_manifest_sha:
            raise ValueError('Dataset manifest differs from the original long run')
        if inputs != protocol['input_sha256']:
            raise ValueError('Dataset hashes differ from the original long run')
        if sha256(output/'stats.npz') != protocol['stats_sha256']:
            raise ValueError('Normalization statistics differ from the original long run')
        for name, expected in protocol['source_sha256'].items():
            if sha256(ROOT/'python'/name) != expected:
                raise ValueError(f'Training source differs from the saved run: {name}')
        config = protocol['configuration']
        with np.load(output/'stats.npz', allow_pickle=True) as stats:
            normalization = {key: stats[key].copy() for key in [
                'mean', 'std', 'edge_mean', 'edge_std', 'feature_cols', 'edge_attr_cols']}
        resume_state = torch.load(output/'latest_resume.pt', map_location='cpu', weights_only=True)
    else:
        config = {**SCRATCH_CONFIG, 'epochs': None}
        config['surface_area_scale'] = fit_surface_area_scale(train, config['surface_area_quantile'])
        normalization = fit_normalization(train)
        np.savez_compressed(output/'stats.npz', **normalization,
            configuration_json=json.dumps(config), model_architecture='three-class-mlp',
            hidden_dim=config['hidden_dim'], num_layers=config['num_layers'], adapter_dim=config['adapter_dim'],
            dropout=config['dropout'], encoder_sharing='shared', inference_mode='full',
            postprocessing='none', preserve_local_geometry=config['preserve_local_geometry'])
        protocol = dict(configuration=config, budget_hours=hours, input_sha256=inputs,
            data_bundle=str(source), periodic_evaluation_set='validation' if validation is not None else 'legacy_test',
            dataset_manifest_sha256=dataset_manifest_sha,
            stats_sha256=sha256(output/'stats.npz'),
            started_utc=datetime.now(timezone.utc).isoformat(),
            training_aircraft=train.model_name.nunique(), training_faces=len(train),
            evaluation_aircraft=test.model_name.nunique(), evaluation_faces=len(test),
            gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            initialization='Random; no pretrained encoder, teacher or cached targets',
            postprocessing=False, checkpoint_selection='Final model after optimization time budget; no test-based selection',
            timing='CUDA-synchronized forward/backward/optimizer epoch time only; '
                   'preparation, checkpoint I/O and periodic evaluation excluded',
            checkpoint_interval_seconds=900, evaluation_interval_seconds=1800)
        sources = ['recognition/train_long.py', 'recognition/train_scratch.py', 'recognition/train.py',
                   'recognition/model.py', 'recognition/graph.py', 'recognition/predict.py']
        protocol['source_sha256'] = {}
        for name in sources:
            path = output/'source_snapshot'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/'python'/name, path)
            protocol['source_sha256'][name] = sha256(path)
        atomic_json(output/'protocol.json', protocol)
        resume_state = None
    graphs, test_graphs = build_graphs(train, normalization), build_graphs(test, normalization)
    validation_graphs = build_graphs(validation, normalization) if validation is not None else None
    print(f'Long GNN: {len(graphs)} training aircraft, {hours:.2f} optimization hours, {device}', flush=True)
    result = train_for_budget(graphs, validation_graphs if validation_graphs is not None else test_graphs, normalization, output, config, inputs,
                              hours * 3600., device, resume_state=resume_state)
    evaluation_started = time.perf_counter()
    if validation is not None:
        evaluate(output, validation_graphs, normalization, manifest, validation, config, device, source,
                 evaluation_name='validation')
    evaluate(output, test_graphs, normalization, manifest, test, config, device, source)
    if any(sha256(path)!=digest for path,digest in inputs.items()):
        raise ValueError('Dataset changed during long training')
    if sha256(source/'manifest.json')!=dataset_manifest_sha:
        raise ValueError('Dataset manifest changed during long training')
    changed = [name for name, expected in protected.items() if sha256(ACTIVE/name) != expected]
    if changed:
        raise ValueError(f'Official bundle changed during long training: {changed}')
    result.update(status='PASS', postprocessing=False, official_bundle_unchanged=True,
                  evaluation_seconds=time.perf_counter()-evaluation_started,
                  invocation_wall_seconds=time.perf_counter()-started,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(output/'complete.json', result)
    atomic_json(output/'status.json', dict(result, status='COMPLETE'))
    print(json.dumps(result), flush=True)
