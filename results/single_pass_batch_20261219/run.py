"""Run disjoint CAD cases and count actual network evaluations for each aircraft."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'python'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')


def run(name):
    import torch
    from cad import pipeline
    from recognition.model import ThreeClassGNN

    torch.set_num_threads(1)
    pipeline.EVIDENCE = HERE
    stem = pipeline.stage_stem(name)
    folder = HERE / 'cad' / stem
    trace = folder / 'inference.json'
    calls = []

    def observe(module, inputs, output):
        if isinstance(module, ThreeClassGNN):
            calls.append(list(output.shape))

    started = time.monotonic()
    hook = torch.nn.modules.module.register_module_forward_hook(observe)
    try:
        pipeline.run_cad(only=stem)
    finally:
        hook.remove()
    record = json.loads((folder / 'record.json').read_text(encoding='utf-8'))
    if not calls and trace.is_file():
        return stem, 'verified cache'
    if calls != [[record['original']['faces'], 3]]:
        raise RuntimeError((stem, calls))
    pipeline.save(trace, dict(aircraft=name, device='cpu', forward_shapes=calls,
                              seconds=time.monotonic()-started,
                              predictions_sha256=record['original_predictions_sha256']))
    return stem, calls


if __name__ == '__main__':
    from collections import Counter
    with (ROOT/'data/splits/test.csv').open(encoding='utf-8-sig', newline='') as stream:
        sizes = Counter(row['model_name'] for row in csv.DictReader(stream))
    order = sorted(sizes, key=lambda n: -(sizes[n] + 2000*('DC-10' in n)))
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(run, name) for name in order]
        for task in as_completed(tasks):
            print('VERIFIED', task.result(), flush=True)
    from cad import pipeline
    pipeline.EVIDENCE = HERE
    pipeline.run_cad()
