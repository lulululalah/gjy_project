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
from collections import Counter
import pandas as pd
def payload(step):
    s=step.read_bytes()
    return hashlib.sha256(s[s.index(b'DATA;'):]).hexdigest()
def run():
    active=read(R/'results/current_model/cad_latest.json')
    frozen=read(R/active['summary'])
    test=pd.read_csv(R/'data/splits/test.csv')
    frozen_labels=pd.read_csv(R/'model/final_detection_model/evaluation/predictions.csv')
    stage=read(BASE/'stage2/summary.json')['per_aircraft']
    truth={v['model_name']:v for v in [read(f) for f in (O/'cad').glob('*/record.json')] if v.get('complete')}
    assert len(truth)==25 and set(truth)==set(test.model_name)
    rows=[]
    for a in frozen:
        n=a['model_name'];b=truth[n]
        root=(R/b['final']['path']).parent
        for k in ['route','reconstruction_profile','original','detector_sha256']:
            assert a[k]==b[k],(n,k)
        for case in [a,b]:
            for k in ['original','rivet_endpoint','final']:
                assert sha(R/case[k]['path'])==case[k]['sha256']
        src=test[test.model_name==n].sort_values('id')
        pred=frozen_labels[frozen_labels.model_name==n].sort_values('face_id')
        src_gt=pd.read_csv(root/'original.pred.csv').sort_values('face_id')
        assert (src_gt.face_id.values==src.id.values).all() and (src_gt.pred_label.values==src.label.values).all()
        assert (pred.face_id.values==src.id.values).all()
        assert sum(pred.pred_label==1)==a['rivet_candidates']
        assert sum(src.label==1)==b['rivet_candidates']
        assert b['operator_candidates']==sum(src.label==2)==b['surface_candidates']
        assert b['rivet_candidates']==sum(src_gt.pred_label==1)
        bind=read(root/'binding.json')
        assert bind['source']==b['original']['sha256'] and bind['intermediate']==b['rivet_endpoint']['sha256']
        assert set(map(int,bind['mapped']))==set(src.id[src.label==2])
        gt=pd.read_csv(root/'surface_candidates.csv')
        assert set(bind['mapped'].values())==set(gt.face_id[gt.pred_label==2])
        assert len(set(bind['mapped'].values()))==b['operator_candidates']
        if b['rivet_outcome'] in ('complete','partial'):
            assert read(root/'rivet_validation.json')['accepted']
        else:assert b['rivet_endpoint']['sha256']==b['original']['sha256']
        if b['surface_operation_succeeded']:
            assert read(root/'surface_validation.json')['accepted']
        else:assert b['final']['sha256']==b['rivet_endpoint']['sha256']
        for fn in ('rivet_validation.json','surface_validation.json'):
            if (root/fn).exists():assert not read(root/fn).get('error'),(n,fn,read(root/fn))
        for op in b['operations']:
            if op['returncode']!=0:
                txt=(R/op['log']).read_text(encoding='utf8',errors='replace')
                if 'ModuleNotFoundError' in txt or 'ImportError' in txt:raise RuntimeError(n)
        def fields(v,prefix):
            return {prefix+'_'+k:t for k,t in dict(rivet_n=v['rivet_candidates'],rivet=v['rivet_outcome'],
              remaining=v['remaining_selected_rivet_faces'] if v['rivet_candidates'] else 0,intermediate=v['rivet_endpoint']['faces'],
              cosmetic_n=v['operator_candidates'],cosmetic='accepted' if v['surface_operation_succeeded'] else ('rejected' if v['operator_candidates'] else 'none'),
              final=v['final']['faces'],reduced=int(v['final']['faces']<v['original']['faces'])).items()}
        rows.append(dict(model_name=n,original=a['original']['faces'],**fields(a,'pred'),**fields(b,'gt'),
          same_rivet_ids=bool(((src.label.values==1)==(pred.pred_label.values==1)).all()),same_intermediate_data=bind['reference_geometry_identical'],
          same_final_data=payload(R/a['final']['path'])==payload(R/b['final']['path']),record_sha256=sha(root/'record.json')))
    out=pd.DataFrame(rows)
    assert len(out)==25 and out.original.sum()==26420 and out.gt_rivet_n.sum()==1170 and out.gt_cosmetic_n.sum()==812
    assert out.pred_cosmetic_n.sum()==sum(z['stage2']['tp']+z['stage2']['fp'] for z in stage)
    out.to_csv(O/'cad_paired.csv',index=False)
    def totals(p):
        return dict(rivet_faces=int(out[p+'_rivet_n'].sum()),rivet=dict(Counter(out[p+'_rivet'])),
           cosmetic_faces=int(out[p+'_cosmetic_n'].sum()),cosmetic=dict(Counter(out[p+'_cosmetic'])),
           final_faces=int(out[p+'_final'].sum()),model_count_reduced=int(out[p+'_reduced'].sum()))
    summary=dict(aircraft=25,original=26420,pred=totals('pred'),gt=totals('gt'),
      identical_rivet_sets=int(out.same_rivet_ids.sum()),identical_intermediate=int(out.same_intermediate_data.sum()),
      identical_final_payload=int(out.same_final_data.sum()),equal_final_counts=int(sum(out.pred_final==out.gt_final)),
      gt_fewer=int(sum(out.gt_final<out.pred_final)),gt_more=int(sum(out.gt_final>out.pred_final)),
      transitions={f'{a}_to_{b}':int(len(v)) for (a,b),v in out.groupby(['pred_cosmetic','gt_cosmetic'])},
      original_test_sha256=sha(R/'data/splits/test.csv'),pred_source_sha256=sha(R/active['summary']),pair_sha256=sha(O/'cad_paired.csv'),
      pipeline_sha256=sha(R/'python/cad/pipeline.py'),detector_sha256=active['detector_sha256'])
    save(O/'cad_summary.json',summary)
    save(O/'cad/summary.json',[truth[v['model_name']] for v in frozen])
    print(summary)
if __name__=='__main__':run()
