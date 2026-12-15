from pathlib import Path
import csv, json, hashlib, os, sys, time, subprocess, shutil
O=Path(__file__).resolve().parent
R=O.parents[1]
W=R/'work'/O.name
BASE=R/'results/paper_evidence_completion_20261214'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,obj):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,f)
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
from concurrent.futures import ThreadPoolExecutor
exe=W/'build/Release/CachedSegment.exe'
if not exe.exists():shutil.copy2(W/'build/Release/Release/CachedSegment.exe',exe)
executables={sha(exe),sha(W/'build/Release/Detector.exe')}
dest=O/'segments'
dest.mkdir(exist_ok=True)
def extract(job):
    key,step,expected=job
    out=dest/(key+'.csv')
    log=dest/(key+'.log')
    info=dest/(key+'.json')
    h=sha(step)
    assert not expected or h==expected, step
    if info.exists() and read(info)['source']==h and read(info)['detector'] in executables and read(info)['csv']==sha(out):
        return
    pending=W/'pending.json'
    if pending.exists() and key in read(pending):
        import psutil
        procid=read(pending)[key]
        try:
            prev=psutil.Process(procid)
            if str(out) in prev.cmdline():
                prev.wait(timeout=650)
        except psutil.NoSuchProcess:pass
        except psutil.TimeoutExpired:raise RuntimeError(('export still in progress',key))
        if out.exists() and b'Inference CSV ready.' in log.read_bytes():
            save(info,dict(key=key,detector=sha(W/'build/Release/Detector.exe'),source=h,csv=sha(out),seconds=None))
            print(key,'recovered',flush=True)
            return
    t=time.perf_counter()
    with log.open('wb') as f:
        rc=subprocess.run([str(exe),'--predict',str(step),str(out)],cwd=W,stdout=f,stderr=subprocess.STDOUT,timeout=1500)
    if rc.returncode or not out.exists() or out.stat().st_size<200:raise RuntimeError((key,rc.returncode))
    save(info,dict(key=key,detector=sha(exe),source=h,csv=sha(out),seconds=time.perf_counter()-t))
    print(key,'OK',round(time.perf_counter()-t,2),flush=True)
with (R/'data/index.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
cases=read(BASE/'rivet_cohort/index.json')['cases']
jobs=[(v['dataset_id'],R/'data'/v['step'],None) for v in rows]
jobs.sort(key=lambda x:-x[1].stat().st_size)
for c in cases:
    b=read(R/c['binding'])
    step=R/b['step']
    assert sha(R/c['features'])==b['inputs'][Path(c['features']).name]
    jobs.append((c['key'],step,b['inputs'][step.name]))
assert len(set(x[0] for x in jobs))==len(jobs)==221
with ThreadPoolExecutor(max_workers=8) as pool:
    pending=read(W/'pending.json') if (W/'pending.json').exists() else {}
    jobs=sorted(jobs,key=lambda j:0 if j[0] not in pending and len(j[0])==3 else (1 if len(j[0])==3 else 2))
    tasks=[pool.submit(extract,j) for j in jobs]
    for fut in tasks:fut.result()
print('COMPLETE',len(jobs))
