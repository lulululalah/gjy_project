from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'python'))
from geometry.measure import load_step
from cad.rivets import mapped,face_signature
records=json.loads((ROOT/'results/cosmetic_safety_fix_20261214/cad/summary.json').read_text())
rec=records[0];orig=pd.read_csv(ROOT/'data/splits/test.csv');orig=orig[orig.model_name==rec['model_name']]
source=mapped(load_step(ROOT/rec['original']['path']));target=mapped(load_step(ROOT/rec['rivet_endpoint']['path']))
current=pd.read_csv(Path(__file__).resolve().parent/'stage2/aircraft_014_windows/features.csv')
for fid in orig.loc[orig.label==2,'id']:
    sig=face_signature(source.FindKey(int(fid)));row=orig[orig.id==fid].iloc[0]
    print('ORIGINAL',fid,sig,'CSV',row[['area','centerX','centerY','centerZ','surfaceType']].to_dict())
    diff=np.linalg.norm(current[['centerX','centerY','centerZ']].to_numpy()-sig['center'],axis=1)
    for i in np.argsort(diff)[:3]:
        tid=int(current.id.iloc[i]);print('NEAREST',tid,face_signature(target.FindKey(tid)),current.iloc[i][['area','centerX','centerY','centerZ','surfaceType']].to_dict())
