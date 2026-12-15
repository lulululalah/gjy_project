"""Three counterbalanced fresh timings and one finer-mesh comparison on fixed CAD-v9 pairs."""
from pathlib import Path
import argparse,copy,hashlib,json,os,random,shutil,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[2];WORK=Path(__file__).resolve().parent
OUT=ROOT/'results/mesh_followup_20261214';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(temp,p)

def protocol():
    summary=ROOT/'results/gmsh_cosmetic_safe_20261214/summary.json';old=json.loads(summary.read_text())
    cases=[r for r in old['cases'] if r['complete_pair']];assert len(cases)==22
    source=OUT/'source/gmsh_surface.py';source.parent.mkdir(exist_ok=True)
    if not source.exists():shutil.copy2(ROOT/'python/geometry/gmsh_surface.py',source)
    assert sha(source)==old['worker_source_sha256']
    for row in cases:
        control_path=(ROOT/row['original_record']).parent/'controls.json'
        control=json.loads(control_path.read_text());assert control['level']=='medium'
        row['controls_sha256']=sha(control_path)
        for level in ['medium','fine']:
            cfg=copy.deepcopy(control)
            if level=='fine':cfg.update(level='fine',size_max=control['reference_diagonal']/65,size_local=.4*control['reference_diagonal']/65,size_min=control['reference_diagonal']/6500)
            save(OUT/'controls'/row['id']/(level+'.json'),cfg)
    plan=[];generator=random.Random(20261214)
    for level,repeats in [('medium',3),('fine',1)]:
        for repeat in range(1,repeats+1):
            order=cases.copy();generator.shuffle(order)
            for i,row in enumerate(order):
                variants=['original','simplified'] if (repeat+i)%2==0 else ['simplified','original']
                for variant in variants:plan.append(dict(id=row['id'],variant=variant,level=level,repeat=repeat))
    value=dict(protocol_id='cad-v9-mesh-repeat-and-refinement-20261214',original_summary_sha256=sha(summary),cad_summary_sha256=old['cad_summary_sha256'],
      cases=cases,plan=plan,worker_source_sha256=sha(source),worker_timeout_seconds=180,
      primary='Three fresh single-thread trials per endpoint at D/45; counterbalanced endpoint order; per-model medians and paired median-time differences.',
      secondary='One fresh single-thread D/65 pair per model; compare surface discretisation at a finer fixed size. Fine timing is exploratory, not a repeated-timing result.',
      cohort='The 22 previously complete baseline pairs, fixed before the follow-up results. Original failures 019/079/082 remain recorded in the complete 25-model experiment.',
      physical_controls='Both endpoints use the original reference box and spatial bands. Only size_max/local/min change for D/65.',
      concurrency='Serial fresh Gmsh workers after this follow-up training and native geometry queries finish; unrelated desktop load is observed, not controlled.',
      failures='Report all attempts. Do not tune controls or replace a failed measurement with an earlier faster trial.')
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==value
    else:save(p,value)
    return value

def wait_for_research():
    while True:
        gpu=WORK/'execution_status.json';geo=WORK/'geometry/summary.json'
        g=json.loads(gpu.read_text()).get('status') if gpu.exists() else None
        h=json.loads(geo.read_text()).get('status') if geo.exists() else None
        if g=='FAILED':raise RuntimeError('GPU follow-up failed; resolve it before mesh timings.')
        if g=='GPU_PHASES_COMPLETED' and h=='COMPLETED':return
        save(OUT/'status.json',dict(status='WAITING_FOR_OTHER_RESEARCH',gpu=g,geometry=h))
        time.sleep(10)

def execute(job,spec):
    case=next(r for r in spec['cases'] if r['id']==job['id']);variant=job['variant'];level=job['level'];repeat=job['repeat']
    step=ROOT/case[variant+'_step'];assert sha(step)==case[variant+'_step_sha256']
    output=OUT/'meshes'/job['id']/level/f'r{repeat}_{variant}.json';output.parent.mkdir(parents=True,exist_ok=True)
    controls=OUT/'controls'/job['id']/(level+'.json')
    if output.exists():
        previous=json.loads(output.read_text())
        if previous.get('worker_finished'):
            assert previous['protocol_sha256']==sha(OUT/'protocol.json') and previous['step_sha256']==sha(step)
            return previous
        raise RuntimeError(f'Unfinished worker record requires explicit recovery: {output}')
    command=[sys.executable,'-B',str(OUT/'source/gmsh_surface.py'),str(step),'--gmsh-module-dir',str(ROOT/'work/gmsh_runtime_4_15_2'),
       '--controls',str(controls),'--repeats','1','--output',str(output)]
    if level=='medium' and repeat>1:command.append('--metrics-only')
    env=os.environ.copy();env['KMP_DUPLICATE_LIB_OK']='TRUE'
    started=time.time();cpu_before=psutil.cpu_percent(interval=None)
    with output.with_suffix('.log').open('wb') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
          creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        save(OUT/'status.json',dict(status='RUNNING',job=job,pid=process.pid,started_unix=started))
        try:returncode=process.wait(timeout=180)
        except subprocess.TimeoutExpired:process.kill();process.wait();returncode='TIMEOUT'
    record=json.loads(output.read_text()) if output.exists() else {}
    record.update(job=job,worker_finished=True,worker_returncode=returncode,worker_wall_seconds=time.time()-started,
       protocol_sha256=sha(OUT/'protocol.json'),worker_source_sha256=spec['worker_source_sha256'],controls_sha256=sha(controls),
       step_sha256=sha(step),cpu_percent_before=cpu_before,cpu_percent_after=psutil.cpu_percent(interval=None),command=command)
    if returncode!=0:record['status']='TIMEOUT' if returncode=='TIMEOUT' else 'FAILED'
    save(output,record);print('MESH_FOLLOWUP',job,record['status'],round(record['worker_wall_seconds'],1),flush=True)
    return record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol-only',action='store_true');parser.add_argument('--wait-for-research',action='store_true');args=parser.parse_args()
    spec=protocol()
    if args.protocol_only:print('Frozen 176-worker mesh follow-up protocol.');return
    if args.wait_for_research:wait_for_research()
    records=[]
    for job in spec['plan']:
        result=execute(job,spec);records.append(dict(job=job,status=result.get('status'),record=str((OUT/'meshes'/job['id']/job['level']/f"r{job['repeat']}_{job['variant']}.json").relative_to(ROOT))))
        save(OUT/'execution_records.json',records)
    save(OUT/'status.json',dict(status='WORKERS_COMPLETED',attempts=len(records),successes=sum(r['status']=='SUCCESS' for r in records)))

if __name__=='__main__':main()
