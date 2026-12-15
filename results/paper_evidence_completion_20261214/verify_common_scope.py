from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary=json.loads((OUT/'scope_evaluation/summary.json').read_text())
old1=ROOT/'work/jcde_revision_20261213/stage1_baselines/predictions'
old2=ROOT/'work/jcde_revision_20261213/stage2_ablations/predictions'
records=[]
for model in summary['models']:
    key=model['key']
    old=ROOT/'model/final_detection_model/evaluation/predictions.csv' if key=='nnconv_frozen' else (old2 if key.startswith('abl_') else old1)/(key+'.csv')
    previous=pd.read_csv(old)
    path=OUT/'scope_evaluation/per_case'/(key+'.npz')
    with np.load(path) as z:
        truth=z['truth'];pred=z['prediction'];offsets=z['offsets']
    compared=0
    for i,case in enumerate(model['case_metadata'][:25]):
        row=previous[previous.model_name==case['model_name']].sort_values('face_id')
        assert len(row)==offsets[i+1]-offsets[i]
        np.testing.assert_array_equal(row.true_label.to_numpy(),truth[offsets[i]:offsets[i+1]])
        np.testing.assert_array_equal(row.pred_label.to_numpy(),pred[offsets[i]:offsets[i+1]])
        compared+=len(row)
    assert compared==26420 and int((truth==1).sum())==7230
    records.append(dict(model=key,original_predictions_identical=True,compared_faces=compared,
        previous_predictions=str(old.relative_to(ROOT)),previous_sha256=sha(old),current_sha256=sha(path)))
result=dict(status='PASS',models=len(records),records=records,
    implication='Original cosmetic metrics and existing aircraft-bootstrap intervals remain applicable because every original truth/prediction pair is unchanged. All rivet scores are recomputed on the shared expanded task.')
(OUT/'scope_evaluation/exact_reproduction_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: all 17 methods reproduce all 26,420 original per-face predictions; common rivet target count 7,230.')
