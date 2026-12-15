"""Keep a reviewable evidence bundle outside the ignored scratch directory."""
from pathlib import Path
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
OUT = ROOT / 'results/paper_evidence_completion_20261214'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    recognition = json.loads((WORK / 'recognition_aggregate.json').read_text(encoding='utf-8'))
    geometry = json.loads((WORK / 'geometry_aggregate.json').read_text(encoding='utf-8'))
    mesh_path = ROOT / 'results/mesh_followup_20261214/verified_summary.json'
    mesh = json.loads(mesh_path.read_text(encoding='utf-8'))
    assert all(r['status'] == 'COMPLETED' for r in [recognition, geometry, mesh])
    paths = []
    for pattern in ['*.py', '*.json', 'source_snapshot/**/*.py', 'executed_sources/*.py',
                    'scope_evaluation/*.json', 'scope_evaluation/per_case/*',
                    'scope_evaluation_extra/*.json', 'scope_evaluation_extra/per_case/*',
                    'rivet_cohort/index.json', 'stage2/index.json', 'stage2/summary.json',
                    'stage2/*/fresh_predictions.npz', 'geometry/protocol.json',
                    'geometry/summary.json', 'geometry/*/result.json', 'oof_*.csv']:
        paths.extend(WORK.glob(pattern))
    for folder in (WORK / 'training').iterdir():
        if folder.is_dir():
            paths.extend(folder / name for name in ['complete.json', 'run_spec.json', 'metrics.json',
                'history.csv', 'predictions.csv', 'stats.npz', 'model.pth', 'cuda_memory.json'])
    index = []
    for source in sorted(set(paths)):
        if not source.is_file():
            continue
        target = OUT / source.relative_to(WORK)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        assert sha(source) == sha(target)
        index.append(dict(source=str(source.relative_to(ROOT)), archived=str(target.relative_to(OUT)),
                          sha256=sha(target), bytes=target.stat().st_size))
    shutil.copy2(mesh_path, OUT / 'mesh_verified_summary.json')
    (OUT / 'archive_index.json').write_text(json.dumps(dict(status='EVIDENCE_ARCHIVED', files=index,
        original_protocol_sha256=sha(WORK / 'protocol.json'),
        mesh_verified_summary_sha256=sha(mesh_path),
        native_mesh_root='results/mesh_followup_20261214',
        native_geometry_sample_root='work/paper_evidence_completion_20261214/geometry',
        source_tracking_note='The first NNConv seed456 run predates per-run runner hashing. Its v1 worker was archived separately; later runs bind their executed worker hash in run_spec.json. Original protocol inputs, final weights, predictions, metrics, complete files and budget histories are verified.',
        portability='Local evidence archive with source snapshots and original-path provenance. This is not a self-contained public data release; raw CAD remains at its recorded source paths.'), indent=2) + '\n')
    print('ARCHIVED', len(index), 'files', OUT)


if __name__ == '__main__':
    main()
