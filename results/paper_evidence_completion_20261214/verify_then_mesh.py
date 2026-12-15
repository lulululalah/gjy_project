"""Finish CPU verification before starting the serial timing experiment."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MESH = ROOT / 'results/mesh_followup_20261214'


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replace-waiter-pid', type=int)
    args = parser.parse_args()
    if args.replace_waiter_pid:
        status = read(MESH / 'status.json')
        assert status['status'] == 'WAITING_FOR_OTHER_RESEARCH'
        assert not (MESH / 'execution_records.json').exists(), 'Do not interrupt collected timings.'
        process = psutil.Process(args.replace_waiter_pid)
        assert str(OUT / 'run_mesh_followup.py').lower() in [a.lower() for a in process.cmdline()]
        save(OUT / 'mesh_verification_gate_amendment.json', dict(created_unix=time.time(),
            stopped_owned_waiter_pid=process.pid, prior_status=status,
            reason='Perform all recognition and native geometry aggregation before timing; avoid known CPU verification load during mesh workers.',
            controls_unchanged=True, mesh_workers_started=0))
        process.terminate(); process.wait(timeout=10)
    while True:
        gpu = read(OUT / 'execution_status.json').get('status')
        geometry = read(OUT / 'geometry/summary.json').get('status')
        save(OUT / 'verification_mesh_status.json', dict(status='WAITING', gpu=gpu, geometry=geometry))
        if gpu == 'FAILED':
            raise RuntimeError('Resolve training/evaluation failure before timing.')
        if gpu == 'GPU_PHASES_COMPLETED' and geometry == 'COMPLETED':
            break
        time.sleep(10)
    for script, arguments in [('aggregate_recognition.py', []), ('aggregate_mesh_geometry.py', ['geometry']), ('run_mesh_followup.py', [])]:
        save(OUT / 'verification_mesh_status.json', dict(status='RUNNING', script=script))
        command = [sys.executable, '-B', str(OUT / script), *arguments]
        with (OUT / ('verified_' + script.removesuffix('.py') + '.log')).open('ab') as stream:
            code = subprocess.call(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        if code:
            save(OUT / 'verification_mesh_status.json', dict(status='FAILED', script=script, returncode=code))
            raise RuntimeError((script, code))
        print('VERIFICATION_GATE_COMPLETE', script, flush=True)
    save(OUT / 'verification_mesh_status.json', dict(status='MESH_WORKERS_COMPLETED'))


if __name__ == '__main__':
    main()
