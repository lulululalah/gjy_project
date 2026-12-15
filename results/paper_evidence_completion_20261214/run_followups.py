"""Serial GPU phases; completed files remain independently verifiable."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
phases=[('common_rivet_scope','evaluate_scope.py',['--device','cuda']),
        ('current_stage2','evaluate_stage2.py',['--device','cuda']),
        ('training_suite','train_suite.py',[]),
        ('followup_rivet_scope','evaluate_scope.py',['--device','cuda','--trained-extra'])]
parser=argparse.ArgumentParser();parser.add_argument('--resume-from');args=parser.parse_args()
if args.resume_from:
    start=next(i for i,p in enumerate(phases) if p[0]==args.resume_from);phases=phases[start:]
history_path=OUT/'execution_phases.json'
records=json.loads(history_path.read_text()) if history_path.exists() else []
snapshots=OUT/'executed_sources';snapshots.mkdir(exist_ok=True)
for name,script,args in phases:
    source=OUT/script;digest=sha(source);snapshot=snapshots/(name+'_'+digest[:12]+'.py')
    if not snapshot.exists():shutil.copy2(source,snapshot)
    command=[sys.executable,'-B',str(source),*args];log=OUT/(name+'.log')
    print('PHASE_START',name,flush=True);started=time.time()
    with log.open('ab') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
          creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        save(OUT/'execution_status.json',dict(status='RUNNING',phase=name,pid=process.pid,command=command,started_unix=started,worker_sha256=digest))
        returncode=process.wait()
    row=dict(phase=name,returncode=returncode,elapsed_seconds=time.time()-started,source_sha256=digest,log=log.name)
    records.append(row);save(OUT/'execution_phases.json',records)
    if returncode:
        save(OUT/'execution_status.json',dict(status='FAILED',**row));raise RuntimeError(row)
    print('PHASE_COMPLETE',name,round(row['elapsed_seconds'],1),'seconds',flush=True)
save(OUT/'execution_status.json',dict(status='GPU_PHASES_COMPLETED',phases=records))
