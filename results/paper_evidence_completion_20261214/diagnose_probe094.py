from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'python'))
from geometry.measure import load_step
from cad.rivets import mapped,face_signature,bounds
folder=ROOT/'work/jcde_revision_20261213/stage3_cad_mesh/ood_rivets'
shape=load_step(folder/'094_chamfer_base.step');faces=mapped(shape)
sigs=json.loads((folder/'094_chamfer_base_sigs.json').read_text());sig=sigs['riv_0']
rows=[]
for fid in range(1,faces.Size()+1):
    value=face_signature(faces.FindKey(fid))
    rows.append(dict(id=fid,**value,center_distance=float(np.linalg.norm(np.array(value['center'])-sig['center'])),area_relative=float(abs(value['area']-sig['area'])/sig['area'])))
print('SIGNATURE',sig,'D',np.linalg.norm(np.diff(bounds(shape),axis=0)))
print(json.dumps(sorted(rows,key=lambda r:r['center_distance'])[:8],indent=2))
