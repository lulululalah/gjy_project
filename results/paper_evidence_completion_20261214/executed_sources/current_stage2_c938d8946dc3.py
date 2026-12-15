from pathlib import Path
import argparse,hashlib,json,os,sys
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'stage2'
sys.path.insert(0,str(ROOT/'python'))
from recognition.graph import build_graph
from recognition.model import create_model
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(y,p):
    tp=int(((y==2)&(p==2)).sum());fp=int(((y!=2)&(p==2)).sum());fn=int(((y==2)&(p!=2)).sum())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,iou=tp/(tp+fp+fn) if tp+fp+fn else 0.)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');args=parser.parse_args()
    torch.set_num_threads(4);device=torch.device(args.device);index=json.loads((OUT/'index.json').read_text())
    assert sha(ROOT/'results/cosmetic_safety_fix_20261214/cad/summary.json')==index['cad_summary_sha256']
    frozen=ROOT/'model/final_detection_model'
    with np.load(frozen/'stats.npz',allow_pickle=True) as z:stats={k:z[k] for k in ['mean','std','edge_mean','edge_std','feature_cols','edge_attr_cols']}
    model=create_model(stats,dict(hidden_dim=64,num_layers=4,adapter_dim=192,dropout=.1,local_only=True,preserve_local_geometry=False)).to(device)
    model.load_state_dict(torch.load(frozen/'model.pth',map_location=device,weights_only=True));model.eval()
    rows=[];truth=[];mapped=[];fresh=[];changed=[]
    for case in index['cases']:
        path=ROOT/case['features'];assert sha(path)==case['features_sha256']
        frame=pd.read_csv(path).sort_values('id').reset_index(drop=True)
        y=np.where(frame.id.isin(case['cosmetic_truth_face_ids']),2,0)
        baseline=np.where(frame.id.isin(case['stage1_mapped_cosmetic_face_ids']),2,0)
        graph=build_graph(frame,stats['mean'],stats['std'],stats['edge_mean'],stats['edge_std'],stats['feature_cols'].tolist(),edge_direction='legacy')
        with torch.no_grad():p=model(graph.to(device)).argmax(1).cpu().numpy()
        output=path.parent/'fresh_predictions.npz';np.savez_compressed(output,face_ids=frame.id.to_numpy(),truth=y,stage1_mapped=baseline,stage2=p)
        row=dict(model_name=case['model_name'],intermediate_faces=len(frame),cosmetic_targets=int((y==2).sum()),
           rivet_changed=case['rivet_changed'],stage1_mapped=score(y,baseline),stage2=score(y,p),
           unmatched_stage1_cosmetic_predictions=case['unmapped_stage1_predictions'],predictions_sha256=sha(output))
        rows.append(row);truth.append(y);mapped.append(baseline);fresh.append(p);changed.append(np.full(len(y),case['rivet_changed']))
        print('STAGE2_EVALUATED',case['stem'],row['stage2'],flush=True)
    truth=np.concatenate(truth);mapped=np.concatenate(mapped);fresh=np.concatenate(fresh);changed=np.concatenate(changed)
    summary=dict(status='COMPLETED',source_index_sha256=sha(OUT/'index.json'),checkpoint_sha256=sha(frozen/'model.pth'),
       device=str(device),aircraft=25,current_intermediate_faces=len(truth),cosmetic_targets=int((truth==2).sum()),
       rivet_changed_aircraft=sum(r['rivet_changed'] for r in rows),
       all_aircraft=dict(stage1_mapped=score(truth,mapped),stage2=score(truth,fresh)),
       rivet_changed_only=dict(stage1_mapped=score(truth[changed],mapped[changed]),stage2=score(truth[changed],fresh[changed])),
       per_aircraft=rows,truth_method='All 812 original cosmetic ground-truth faces independently matched in native STEP geometry. Other intermediate faces are non-cosmetic. Original label propagation and fresh network inference are compared on these same intermediate faces.')
    assert summary['cosmetic_targets']==812
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
