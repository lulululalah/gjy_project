"""Fresh descriptors and prediction-independent cosmetic truth on current Stage-I STEP files."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,os,subprocess,sys
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'stage2'
OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT/'python'))
from geometry.measure import load_step
from cad.rivets import mapped,face_signature,bounds
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rounding_bound(t):return 0. if Decimal(str(t))==0 else .5*10.**Decimal(str(t)).as_tuple().exponent
def payload(p):
    data=p.read_bytes();return hashlib.sha256(data[data.index(b'DATA;'):]).hexdigest()

pointer=json.loads((ROOT/'results/current_model/cad_latest.json').read_text())
summary_path=ROOT/pointer['summary'];summary_bytes=summary_path.read_bytes();records=json.loads(summary_bytes)
test=pd.read_csv(ROOT/'data/splits/test.csv');detector=ROOT/'build/Release/Detector.exe'
assert sha(detector)==pointer['detector_sha256']
all_records=[]
for number,rec in enumerate(records,1):
    stem=Path(rec['final']['path']).parent.name;folder=OUT/stem;folder.mkdir(exist_ok=True)
    source=ROOT/rec['original']['path'];intermediate=ROOT/rec['rivet_endpoint']['path']
    assert sha(source)==rec['original']['sha256'] and sha(intermediate)==rec['rivet_endpoint']['sha256']
    original_predictions=(ROOT/rec['final']['path']).parent/'original.pred.csv'
    inputs=dict(original=sha(source),intermediate=sha(intermediate),detector=sha(detector),original_predictions=sha(original_predictions))
    binding_path=folder/'binding.json';features=folder/'features.csv'
    if binding_path.exists():
        saved=json.loads(binding_path.read_text());assert saved['inputs']==inputs and sha(features)==saved['features_sha256']
        all_records.append(saved);continue
    if not features.exists():
        with (folder/'extraction.log').open('wb') as stream:
            result=subprocess.run([str(detector),'--predict',str(intermediate),str(features)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
        assert result.returncode==0,(stem,(folder/'extraction.log').read_text(errors='replace')[-800:])
    raw=pd.read_csv(features,dtype=str);current=pd.read_csv(features).sort_values('id').reset_index(drop=True)
    assert current.id.tolist()==list(range(1,len(current)+1)) and len(current)==rec['rivet_endpoint']['faces']
    orig_gt=test[test.model_name==rec['model_name']].sort_values('id').reset_index(drop=True)
    pred=pd.read_csv(original_predictions).sort_values('face_id').reset_index(drop=True)
    assert pred.face_id.tolist()==orig_gt.id.tolist()
    orig_shape=load_step(source);original_faces=mapped(orig_shape)
    shape=load_step(intermediate);faces=mapped(shape);box=bounds(orig_shape);scale=float(np.linalg.norm(box[1]-box[0]))
    assert original_faces.Size()==len(orig_gt) and faces.Size()==len(current)
    truth_ids=set(orig_gt.loc[orig_gt.label==2,'id'].astype(int))
    predicted_ids=set(pred.loc[pred.pred_label==2,'face_id'].astype(int))
    source_ids=sorted(truth_ids|predicted_ids)
    identical_data=payload(source)==payload(intermediate)
    centers=current[['centerX','centerY','centerZ']].to_numpy();areas=current.area.to_numpy();types=current.surfaceType.to_numpy()
    quant=np.array([[rounding_bound(t) for t in row] for row in raw[['centerX','centerY','centerZ']].to_numpy()])
    native_cache={};bindings={};unmatched=[];used=set()
    for old_id in source_ids:
        sig=face_signature(original_faces.FindKey(old_id))
        if identical_data:
            actual=face_signature(faces.FindKey(old_id))
            assert actual['surface_type']==sig['surface_type'] and np.isclose(actual['area'],sig['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7))
            assert np.linalg.norm(np.array(actual['center'])-sig['center'])<=max(scale*2e-7,1e-5)
            bindings[old_id]=old_id;used.add(old_id);continue
        # Exported spline moments use a different integration precision. This
        # broad shortlist does not relax the native, one-to-one gate below.
        mask=(types==sig['surface_type'])&np.isclose(areas,sig['area'],rtol=.05,atol=max(scale**2*1e-12,1e-7))
        mask&=np.linalg.norm(centers-np.array(sig['center']),axis=1)<=.05*scale
        matches=[]
        for index in np.flatnonzero(mask):
            fid=int(current.id.iloc[index])
            if fid in used:continue
            if fid not in native_cache:native_cache[fid]=face_signature(faces.FindKey(fid))
            actual=native_cache[fid]
            if actual['surface_type']==sig['surface_type'] and np.isclose(actual['area'],sig['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7)) and np.linalg.norm(np.array(actual['center'])-sig['center'])<=max(scale*2e-7,1e-5):matches.append(fid)
        if len(matches)==1:bindings[old_id]=matches[0];used.add(matches[0])
        elif len(matches)==0:unmatched.append(old_id)
        else:raise ValueError((stem,old_id,matches))
    missing_truth=truth_ids-set(bindings)
    assert not missing_truth,('Cosmetic truth cannot be inferred for modified/missing target faces',stem,sorted(missing_truth))
    saved=dict(model_name=rec['model_name'],stem=stem,inputs=inputs,features=str(features.relative_to(ROOT)),features_sha256=sha(features),
       original_faces=len(orig_gt),intermediate_faces=len(current),rivet_outcome=rec['rivet_outcome'],
       rivet_changed=rec['rivet_endpoint']['faces']!=rec['original']['faces'],
       original_cosmetic_targets=len(truth_ids),mapped_cosmetic_targets=len(truth_ids-set(unmatched)),
       cosmetic_truth_face_ids=sorted(bindings[i] for i in truth_ids),
       stage1_mapped_cosmetic_face_ids=sorted(bindings[i] for i in predicted_ids if i in bindings),
       source_to_intermediate={str(k):v for k,v in bindings.items()},unmapped_stage1_predictions=sorted(predicted_ids-set(bindings)),identical_step_data=identical_data,
       method='Original labels propagated by one-to-one native STEP surface type/area/centroid matching; all cosmetic ground-truth faces must be preserved. Prediction labels do not define truth.')
    save(binding_path,saved);all_records.append(saved)
    print('STAGE2_BOUND',number,'/25',stem,'cosmetic',saved['mapped_cosmetic_targets'],'/',saved['original_cosmetic_targets'],flush=True)
assert summary_path.read_bytes()==summary_bytes
assert len(all_records)==25 and sum(r['mapped_cosmetic_targets'] for r in all_records)==812
save(OUT/'index.json',dict(cases=all_records,cad_protocol=pointer['protocol_id'],cad_summary_sha256=sha(summary_path),
 current_intermediate_faces=sum(r['intermediate_faces'] for r in all_records),cosmetic_targets=812,
 rivet_changed_models=sum(r['rivet_changed'] for r in all_records),detector_sha256=sha(detector)))
print('Stage-II descriptors and native ground-truth binding complete.',flush=True)
