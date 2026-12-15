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
"""Same CAD operators as the reference. Only the two class-label inputs change."""
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(R/'python'))
from cad import pipeline as cad
from cad.rivets import mapped,face_signature,bounds
from geometry.measure import load_step
import pandas as pd
import numpy as np
import torch
torch.set_num_threads(1)
cad.EVIDENCE=O
cad.PROTOCOL_ID='annotated-input-'+cad.PROTOCOL_ID
test=pd.read_csv(R/'data/splits/test.csv')
latest=read(R/'results/current_model/cad_latest.json')
assert sha(cad.DETECTOR)==latest['detector_sha256']
reference={v['model_name']:v for v in read(R/latest['summary'])}
frozen={v['model_name']:v for v in read(BASE/'stage2/index.json')['cases']}
assert set(reference)==set(test.model_name)==set(frozen)
manifest=read(cad.BUNDLE/'manifest.json')
def labels(ids,y):
    out=pd.DataFrame(dict(face_id=np.array(ids,dtype=int),pred_label=np.asarray(y,dtype=int)))
    out['pred_name']=[cad.LABEL_NAMES[k] for k in out.pred_label]
    out['pred_confidence']=1.
    for k,f in enumerate(['background','rivet','surface_feature']):
        out['prob_'+f]=(out.pred_label==k).astype(float)
    out['raw_label']=out.pred_label
    return out
def original(_manifest):
    out=labels(test.id,test.label)
    out.insert(0,'model_name',test.model_name)
    out['true_label']=test.label
    return out
def payload(f):
    raw=f.read_bytes()
    return hashlib.sha256(raw[raw.index(b'DATA;'):]).hexdigest()
def transfer(source,step,features,ids):
    if not ids:return {}
    if payload(source)==payload(step):return {i:i for i in ids}
    a=load_step(source);b=load_step(step)
    old,new=mapped(a),mapped(b)
    lo,hi=bounds(a);scale=float(np.linalg.norm(hi-lo))
    assert new.Size()==len(features)
    centers=features[['centerX','centerY','centerZ']].to_numpy()
    cache={};mapping={}
    for i in sorted(ids):
        sig=face_signature(old.FindKey(i))
        mask=(features.surfaceType==sig['surface_type']) & np.isclose(features.area,sig['area'],rtol=.05,atol=max(scale**2*1e-12,1e-7))
        mask &= np.linalg.norm(centers-sig['center'],axis=1)<=.05*scale
        matches=[]
        for j in features.id[mask].astype(int):
            if j not in cache:cache[j]=face_signature(new.FindKey(j))
            u=cache[j]
            if (u['surface_type']==sig['surface_type'] and np.isclose(u['area'],sig['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7))
             and np.linalg.norm(np.array(u['center'])-sig['center'])<=max(scale*2e-7,1e-5)):
                matches.append(j)
        assert len(matches)==1 and matches[0] not in mapping.values(),(source,i,matches)
        mapping[i]=matches[0]
    return mapping
def intermediate(step,features_path,out,model,stats,device):
    f=pd.read_csv(features_path)
    assert f.id.tolist()==list(range(1,len(f)+1))
    rec=read(out.parent/'record.json')
    n=rec['model_name']
    source=R/rec['original']['path']
    ref=reference[n]
    assert sha(source)==ref['original']['sha256']==frozen[n]['inputs']['original']
    gt=set(test.id[(test.model_name==n)&(test.label==2)])
    mapping=transfer(source,step,f,gt)
    ids=set(mapping.values())
    assert len(ids)==len(gt) and ids<=set(f.id)
    same_step=payload(step)==payload(R/ref['rivet_endpoint']['path'])
    if same_step:assert ids==set(frozen[n]['cosmetic_truth_face_ids'])
    save(out.parent/'binding.json',dict(source=sha(source),intermediate=sha(step),mapped=mapping,
         reference_geometry_identical=same_step,classes='cosmetic target versus other for Stage II'))
    result=labels(f.id,np.where(f.id.isin(ids),2,0))
    result.to_csv(out,index=False)
    return result
cad.load_formal_predictions=original
cad.infer=intermediate
run_save=cad.save
def annotated_save(path,value):
    if path.name=='record.json':
        value['prediction_policy']='Ground truth from test.csv, then one-to-one STEP transfer. No network inference.'
        value['label_source_sha256']=sha(R/'data/splits/test.csv')
    run_save(path,value)
cad.save=annotated_save
def run(n):
    stem=cad.stage_stem(n)
    path=O/'cad'/stem/'record.json'
    if not path.exists() or not read(path).get('complete'):
        cad.run_cad(only=stem,force=True)
    q=read(path);ref=reference[n]
    assert q['complete'] and q['model_name']==n and q['route']==ref['route'] and q['reconstruction_profile']==ref['reconstruction_profile']
    assert q['rivet_candidates']==sum((test.model_name==n)&(test.label==1))
    assert q['operator_candidates']==sum((test.model_name==n)&(test.label==2))
    for k in ['original','rivet_endpoint','final']:assert sha(R/q[k]['path'])==q[k]['sha256']
    return q
if __name__=='__main__':
    # Each independent worker processes disjoint aircraft and uses its own output paths.
    part,total=map(int,sys.argv[1:3])
    ordered=sorted(reference,key=lambda n:-reference[n]['original']['faces'])
    for name in ordered[part::total]:
        v=run(name)
        print('CAD_TRUTH',name,v['rivet_outcome'],v['surface_operation_succeeded'],flush=True)
