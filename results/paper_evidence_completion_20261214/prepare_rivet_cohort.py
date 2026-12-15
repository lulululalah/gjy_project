"""Bind the identical 121 existing probe cases to native STEP face identifiers."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,os,sys
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'rivet_cohort'
OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT/'python'))
from cad.rivets import mapped,face_signature,bounds
from geometry.measure import load_step
SOURCE=ROOT/'work/jcde_revision_20261213/stage3_cad_mesh'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rounding_bound(token):
    return 0. if Decimal(str(token))==0 else .5*10.**Decimal(str(token)).as_tuple().exponent

rows=pd.read_csv(SOURCE/'ood_all25_by_model.csv',dtype={'dataset_id':str})
rows=rows[rows.status=='OK'];assert len(rows)==121 and rows.true_rivet_faces.sum()==6060
records=[]
for number,(_,row) in enumerate(rows.iterrows(),1):
    key=f'{row.dataset_id.zfill(3)}_{row.variant}';folder=SOURCE/'ood_rivets'
    step=folder/(key+'.step');csv=folder/(key+'.csv');sigs_path=folder/(key+'_sigs.json')
    hashes={p.name:sha(p) for p in [step,csv,sigs_path]};output=OUT/(key+'.json')
    if output.exists():
        record=json.loads(output.read_text());assert record['inputs']==hashes
    else:
        raw=pd.read_csv(csv,dtype=str);df=pd.read_csv(csv);signatures=json.loads(sigs_path.read_text())
        shape=load_step(step);faces=mapped(shape);box=bounds(shape);scale=float(np.linalg.norm(box[1]-box[0]))
        assert len(df)==faces.Size() and sorted(df.id.tolist())==list(range(1,len(df)+1))
        centers=df[['centerX','centerY','centerZ']].to_numpy();areas=df.area.to_numpy();types=df.surfaceType.to_numpy()
        quant=np.array([[rounding_bound(t) for t in r] for r in raw[['centerX','centerY','centerZ']].to_numpy()])
        used=set();binding={};native_all=None;fallback_keys=[]
        for key_sig,sig in signatures.items():
            mask=(types==sig['surface_type'])&np.isclose(areas,sig['area'],rtol=.05,atol=max(scale**2*1e-12,1e-7))
            mask&=np.linalg.norm(centers-np.array(sig['center']),axis=1)<=.05*scale
            matches=[]
            for index in np.flatnonzero(mask):
                fid=int(df.id.iloc[index])
                if fid in used:continue
                actual=face_signature(faces.FindKey(fid))
                if actual['surface_type']==sig['surface_type'] and np.isclose(actual['area'],sig['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7)) and np.linalg.norm(np.array(actual['center'])-sig['center'])<=max(scale*2e-7,1e-5):matches.append(fid)
            if not matches:
                if native_all is None:native_all={i:face_signature(faces.FindKey(i)) for i in range(1,faces.Size()+1)}
                matches=[i for i,actual in native_all.items() if i not in used and actual['surface_type']==sig['surface_type'] and np.isclose(actual['area'],sig['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7)) and np.linalg.norm(np.array(actual['center'])-sig['center'])<=max(scale*2e-7,1e-5)]
                fallback_keys.append(key_sig)
            assert len(matches)==1,(key,key_sig,matches)
            binding[key_sig]=matches[0];used.add(matches[0])
        assert len(used)==int(row.true_rivet_faces)
        record=dict(key=key,dataset_id=row.dataset_id.zfill(3),variant=row.variant,
          inputs=hashes,features=str(csv.relative_to(ROOT)),step=str(step.relative_to(ROOT)),
          total_faces=len(df),rivet_face_ids=sorted(used),native_signature_binding=binding,native_full_search_fallback_keys=fallback_keys,
          reference_counts={k:int(row[k]) for k in ['tp','fp','fn']},
          method='CSV geometry shortlists candidates; each assigned face is verified against the native STEP surface type, area and centroid with the original strict tolerances. One-to-one binding required.')
        save(output,record)
    records.append(dict(key=record['key'],binding=str(output.relative_to(ROOT)),binding_sha256=sha(output),**{k:record[k] for k in ['dataset_id','variant','features','total_faces','rivet_face_ids','reference_counts']}))
    if number%10==0 or number==121:print('BOUND',number,'/121',flush=True)
save(OUT/'index.json',dict(cases=records,case_count=121,probe_rivet_targets=6060,
 base_test_csv='data/splits/test.csv',base_rivet_targets=1170,combined_rivet_targets=7230,
 model_independent=True,source_summary_sha256=sha(SOURCE/'ood_all25_by_model.csv')))
print('Native binding complete: 121 cases, 6060 faces; common combined target count 7230.',flush=True)
