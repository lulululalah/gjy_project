"""Resume independent native CAD cases on three CPU workers, with frozen numerics."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib, json, os, subprocess, sys, time
import psutil
import geometry_check as geometry

ROOT=Path(__file__).resolve().parents[2]
WORK=Path(__file__).resolve().parent
OUT=WORK/'geometry'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec=geometry.protocol()
    parents=[]
    for process in psutil.process_iter(['cmdline'],ad_value=[]):
        args=process.info['cmdline'] or []
        if args and str(args[0]).lower().endswith('python.exe') and '--worker' not in args:
            if any(str(a).endswith('geometry_check.py') and Path(a).resolve()==WORK/'geometry_check.py' for a in args):
                parents.append(process)
    assert len(parents)==1,[(p.pid,p.cmdline()) for p in parents]
    parent=parents[0]
    children=parent.children()
    assert all('--worker' in p.cmdline() and str(WORK/'geometry_check.py') in p.cmdline() for p in children)
    amendment=dict(created_unix=time.time(),protocol_sha256=sha(OUT/'protocol.json'),
        worker_sha256=sha(WORK/'geometry_check.py'),native_module_sha256=spec['code_sha256'],
        reason='Independent case queries use three CPU processes; GPU training remains serial. No points, model geometry, distance algorithm, tolerance or result selection change. Geometry query wall times are not used for performance comparisons.',
        stopped_supervisor_pid=parent.pid,resumed_case_pids=[p.pid for p in children],max_workers=3)
    geometry.save(WORK/'geometry_cpu_execution_amendment.json',amendment)
    parent.terminate();parent.wait(10)
    for process in children:
        if process.is_running():process.terminate();process.wait(10)
    complete={}
    pending=[]
    for case in spec['cases']:
        path=OUT/case['id']/'result.json'
        row=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if row.get('status')=='COMPLETED':
            assert row['protocol_sha256']==sha(OUT/'protocol.json')
            complete[case['id']]=row
        else:pending.append(case)

    def publish(status):
        geometry.save(OUT/'summary.json',dict(status=status,
            cases=[complete[c['id']] for c in spec['cases'] if c['id'] in complete],
            protocol_sha256=sha(OUT/'protocol.json')))

    def execute(case):
        command=[sys.executable,'-B',str(WORK/'geometry_check.py'),'--worker','--case',case['id']]
        with (OUT/(case['id']+'.log')).open('ab') as stream:
            code=subprocess.call(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if code:raise RuntimeError((case['id'],code))
        row=json.loads((OUT/case['id']/'result.json').read_text(encoding='utf-8'))
        assert row['status']=='COMPLETED' and row['protocol_sha256']==sha(OUT/'protocol.json')
        return case['id'],row

    publish('RUNNING')
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(execute,case) for case in pending]
        try:
            for future in as_completed(futures):
                identity,row=future.result();complete[identity]=row;publish('RUNNING')
                print('PARALLEL_GEOMETRY_COMPLETE',identity,len(complete),'/25',flush=True)
        except BaseException:
            publish('FAILED');raise
    assert len(complete)==25
    publish('COMPLETED')


if __name__=='__main__':
    main()
