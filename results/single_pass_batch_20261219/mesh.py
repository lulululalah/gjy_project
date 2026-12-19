"""Independent D/45 completion and mesh count check. Concurrent times are diagnostic only."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from cad.candidates import stage_stem
from geometry.gmsh_surface import size_controls


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh(case, variant, step, expected):
    folder = HERE / 'meshes' / case['id']
    folder.mkdir(parents=True, exist_ok=True)
    controls = ROOT / case['controls_source']
    config = read(controls)
    assert sha(step) == expected and sha(controls) == case['controls_sha256']
    assert config == size_controls(config['reference_bounds'], 'medium')
    target = folder / (variant+'.json')
    if not target.exists():
        args = [sys.executable, '-B', ROOT/'python/main.py', 'mesh-gmsh', step,
                '--gmsh-module-dir', ROOT/'work/gmsh_runtime_4_15_2', '--controls', controls,
                '--repeats', '1', '--output', target]
        with target.with_suffix('.log').open('wb') as stream:
            try:
                op = subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
                if op.returncode and (not target.exists() or read(target)['status'] != 'FAILED'):
                    raise RuntimeError((target, op.returncode))
            except subprocess.TimeoutExpired:
                record = read(target)
                record.update(status='TIMEOUT', timeout_seconds=180)
                target.write_text(json.dumps(record, indent=2), encoding='utf-8')
    rec = read(target)
    assert rec['step_sha256'] == expected and rec['gmsh_version'] == '4.15.2'
    assert rec['controls'] == config
    if variant == 'original':
        assert size_controls(rec['imported_bounds'], 'medium') == config
    result = dict(id=case['id'], variant=variant, status=rec['status'], step_sha256=expected,
                  record=str(target.relative_to(ROOT)), controls_sha256=case['controls_sha256'])
    if rec['status'] == 'SUCCESS':
        stats = rec['runs'][0]
        with np.load(target.with_suffix('.npz')) as arr:
            assert len(arr['triangles']) == stats['triangle_count'] > 0
            assert len(arr['points']) == stats['referenced_node_count']
        result.update(msh_sha256=sha(target.with_suffix('.msh')), **stats)
    elif rec['status'] not in ('FAILED', 'TIMEOUT'):
        raise ValueError(target)
    print(case['id'], variant, rec['status'], flush=True)
    return result


def main():
    cases = read(ROOT/'results/gmsh_surface_25_20261214/protocol.json')['cases']
    assert len(cases) == 25
    pending = [(c, v) for v in ('original', 'simplified') for c in cases]
    pending.sort(key=lambda item: item[0]['id'] not in ('019','079','069','036','076','075'))
    results = []
    running = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending or running:
            for case, variant in pending.copy():
                if len(running) >= 4 or psutil.virtual_memory().available < 2.5e9:
                    break
                if variant == 'original':
                    step, expected = Path(case['original']), case['original_sha256']
                else:
                    folder = HERE / 'cad' / stage_stem(case['model_name'])
                    if not (folder/'inference.json').exists():
                        continue
                    rec = read(folder/'record.json')
                    assert rec['complete'] and rec['original']['sha256'] == case['original_sha256']
                    step, expected = ROOT/rec['final']['path'], rec['final']['sha256']
                running.add(pool.submit(mesh, case, variant, step, expected))
                pending.remove((case,variant))
            if not running:
                time.sleep(4)
                continue
            done, running = wait(running, return_when=FIRST_COMPLETED, timeout=4)
            results.extend(task.result() for task in done)
    (HERE/'mesh_records.json').write_text(json.dumps(sorted(results, key=lambda r:(r['id'],r['variant'])),
                                                    indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
