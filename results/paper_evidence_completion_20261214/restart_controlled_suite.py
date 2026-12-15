"""Resume owned training from its atomic checkpoint after the prospective control amendment."""
from pathlib import Path
import json,os,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
status=json.loads((OUT/'execution_status.json').read_text())
assert status['status']=='RUNNING' and status['phase']=='training_suite'
process=psutil.Process(status['pid']);assert any(str(OUT/'train_suite.py').lower()==str(arg).lower() for arg in process.cmdline())
assert not (OUT/'training/full_graph_update_matched').exists(),'Do not reinterpret an already started control.'
assert (OUT/'training/nnconv_seed789/resume.pth').exists()
(OUT/'checkpoint_restart.json').write_text(json.dumps(dict(
 reason='Prospective matched-update control also matches labelled-face exposures. Stop the owned worker and resume unchanged local training from its latest atomic checkpoint; no validation score guides the restart.',
 prior_pid=process.pid,prior_status=status,created_unix=time.time()),indent=2)+'\n')
process.terminate()
for _ in range(50):
    current=json.loads((OUT/'execution_status.json').read_text())
    if current['status']=='FAILED':break
    time.sleep(.2)
else:raise RuntimeError('Prior controller did not settle')
# The old waiting mesh driver must observe the stopped controller before restart.
time.sleep(12)
log=(OUT/'resumed_controller.log').open('ab')
controller=subprocess.Popen([sys.executable,'-B',str(OUT/'run_followups.py'),'--resume-from','training_suite'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
 creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
for _ in range(100):
    current=json.loads((OUT/'execution_status.json').read_text())
    if current['status']=='RUNNING':break
    time.sleep(.2)
else:raise RuntimeError('Resumed controller did not start')
mesh_log=(OUT/'resumed_mesh_controller.log').open('ab')
mesh=subprocess.Popen([sys.executable,'-B',str(OUT/'run_mesh_followup.py'),'--wait-for-research'],cwd=ROOT,stdout=mesh_log,stderr=subprocess.STDOUT,
 creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
(OUT/'resumed_processes.json').write_text(json.dumps(dict(controller_pid=controller.pid,mesh_driver_pid=mesh.pid),indent=2)+'\n')
print('Resumed controlled suite and waiting mesh driver.',flush=True)
code=controller.wait();print('GPU_CONTROLLER_EXIT',code,flush=True)
if code:raise SystemExit(code)
code=mesh.wait();print('MESH_CONTROLLER_EXIT',code,flush=True)
raise SystemExit(code)
