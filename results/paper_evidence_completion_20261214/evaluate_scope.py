"""Re-evaluate every retained model on exactly the same class-specific cohorts."""
from pathlib import Path
import argparse,gc,hashlib,json,os,sys
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'python'),str(ROOT/'work/jcde_revision_20261213/stage1_baselines'),str(ROOT/'work/jcde_revision_20261213/stage2_ablations')]
from recognition.model import create_model
from recognition.graph import build_graph,compute_class_weights
from recognition.predict import compute_metrics
from recognition.train_scratch import fit_normalization,build_graphs
from run_stage1_baselines import MLP46D,StandardGNN4L,AAGNetAdapted,WeightedCART
from run_stage2a_ablations import TwoLayerNNConvGNN,fit_norm_for_cols

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def counts(y,p,label=1):
    tp=int(((y==label)&(p==label)).sum());fp=int(((y!=label)&(p==label)).sum());fn=int(((y==label)&(p!=label)).sum())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
       f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,iou=tp/(tp+fp+fn) if tp+fp+fn else 0.)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');parser.add_argument('--only');parser.add_argument('--trained-extra',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);device=torch.device(args.device)
    index_path=OUT/'rivet_cohort/index.json';cohort=json.loads(index_path.read_text());assert cohort['combined_rivet_targets']==7230
    train=pd.read_csv(ROOT/'data/splits/train.csv');test=pd.read_csv(ROOT/'data/splits/test.csv')
    frozen=ROOT/'model/final_detection_model'
    with np.load(frozen/'stats.npz',allow_pickle=True) as z:base={k:z[k] for k in ['mean','std','edge_mean','edge_std','feature_cols','edge_attr_cols']}
    norm_check=fit_normalization(train,window_structure=False)
    for key in ['mean','std','edge_mean','edge_std']:np.testing.assert_allclose(base[key],norm_check[key],rtol=1e-7,atol=1e-9)
    frames=[];case_metadata=[]
    for name,sub in test.groupby('model_name',sort=True):
        frames.append(sub.sort_values('id').reset_index(drop=True));case_metadata.append(dict(key=name,scope='original',model_name=name))
    for case in cohort['cases']:
        binding=json.loads((ROOT/case['binding']).read_text());path=ROOT/case['features']
        assert sha(path)==binding['inputs'][path.name]
        frame=pd.read_csv(path).sort_values('id').reset_index(drop=True);frame['label']=frame.id.isin(case['rivet_face_ids']).astype(int)
        frames.append(frame);case_metadata.append(dict(key=case['key'],scope='probe',model_name=frame.model_name.iloc[0],dataset_id=case['dataset_id']))
    assert sum(int((f.label==1).sum()) for f in frames)==7230
    old_baselines=json.loads((ROOT/'work/jcde_revision_20261213/stage1_baselines/stage1_baselines_summary.json').read_text())
    old_ablations=json.loads((ROOT/'work/jcde_revision_20261213/stage2_ablations/stage2a_ablations_summary.json').read_text())
    old={r['key']:r for r in old_baselines+old_ablations}
    cfg=dict(hidden_dim=64,num_layers=4,adapter_dim=192,dropout=.1,local_only=True,preserve_local_geometry=False)
    ck1=ROOT/'work/jcde_revision_20261213/stage1_baselines/checkpoints';ck2=ROOT/'work/jcde_revision_20261213/stage2_ablations/checkpoints'
    specs=[dict(key='nnconv_frozen',checkpoint=frozen/'model.pth',model='nnconv')]
    specs.extend(dict(key=k,checkpoint=ck1/(k+'.pth'),model=k) for k in ['mlp_46d','graphsage_4l','gcn_4l','aagnet_adapted','gatv2_4l'])
    specs.extend(dict(key=k,checkpoint=ck2/(k+'.pth'),model='nnconv') for k in ['abl_full_graph','abl_k2_layers','abl_k3_layers','abl_with_edge_counts','abl_no_edge_attrs','abl_no_position'])
    new_expected={}
    if args.trained_extra:
        jobs=json.loads((OUT/'protocol.json').read_text())['jobs'];specs=[]
        for job in jobs:
            if job['split']!='fixed':continue
            folder=OUT/'training'/job['tag'];complete=json.loads((folder/'complete.json').read_text())
            assert sha(folder/'model.pth')==complete['outputs']['model.pth']
            specs.append(dict(key=job['tag'],checkpoint=folder/'model.pth',model={'nnconv':'nnconv','gatv2':'gatv2_4l','mlp':'mlp_46d'}[job['model']]))
            new_expected[job['tag']]=json.loads((folder/'metrics.json').read_text())['summary']['confusion']
    outputs=OUT/('scope_evaluation_extra' if args.trained_extra else 'scope_evaluation');outputs.mkdir(exist_ok=True)
    spec_file=outputs/'protocol.json'
    spec=dict(cohort_sha256=sha(index_path),train_csv_sha256=sha(ROOT/'data/splits/train.csv'),test_csv_sha256=sha(ROOT/'data/splits/test.csv'),
      checkpoints={r['key']:sha(r['checkpoint']) for r in specs},class_scope='Rivet counts pool the fixed original benchmark and exactly the same 121 probe graphs for every model; cosmetic, background and overall accuracy use the original 25-aircraft corpus only.',
      macro_policy='Do not average differently scoped class scores or retain the original foreground macro-F1 in a row that displays pooled rivet F1.',
      source_sha256=sha(Path(__file__)))
    if spec_file.exists():assert json.loads(spec_file.read_text())==spec
    else:save(spec_file,spec)
    graph_cache={};results=[];percase_dir=outputs/'per_case';percase_dir.mkdir(exist_ok=True)
    def run_predictions(key,fn,normalization=None,zero_edges=False):
        nonlocal results
        metric_path=outputs/(key+'.json')
        if metric_path.exists():
            saved=json.loads(metric_path.read_text());assert saved['protocol_sha256']==sha(spec_file);results.append(saved);return
        all_y=[];all_p=[];rows=[];offsets=[0]
        if normalization is not None:
            cols=tuple(normalization['feature_cols'].tolist())
            if cols not in graph_cache:
                graph_cache[cols]=[build_graph(frame,normalization['mean'],normalization['std'],normalization['edge_mean'],normalization['edge_std'],list(cols),edge_direction='legacy') for frame in frames]
            graphs=graph_cache[cols]
        for i,(frame,meta) in enumerate(zip(frames,case_metadata)):
            if normalization is None:prediction=np.asarray(fn(frame),dtype=int)
            else:
                g=graphs[i].clone()
                if zero_edges:g.edge_attr=torch.zeros_like(g.edge_attr)
                with torch.no_grad():prediction=fn(g.to(device)).argmax(1).cpu().numpy()
            y=frame.label.to_numpy(dtype=int);all_y.append(y);all_p.append(prediction);offsets.append(offsets[-1]+len(y))
            row=dict(**meta,**counts(y,prediction));rows.append(row)
            if key=='nnconv_frozen' and meta['scope']=='probe':
                expected=cohort['cases'][i-25]['reference_counts']
                assert all(row[k]==expected[k] for k in ['tp','fp','fn']),(meta['key'],row,expected)
            if i%40==0:print('SCOPE',key,i,'/146',flush=True)
        base_y=np.concatenate(all_y[:25]);base_p=np.concatenate(all_p[:25]);classes,summary=compute_metrics(base_y,base_p)
        if key in old:assert summary['confusion']==old[key]['confusion'],('Original benchmark reproduction mismatch',key,summary['confusion'],old[key]['confusion'])
        if key in new_expected:assert summary['confusion']==new_expected[key],('Follow-up checkpoint reproduction mismatch',key)
        combined=counts(np.concatenate(all_y),np.concatenate(all_p))
        result=dict(key=key,protocol_sha256=sha(spec_file),rivet=combined,cosmetic=counts(base_y,base_p,2),
           original_benchmark=dict(classes=classes,summary=summary),cases=len(rows),case_metadata=case_metadata,
           accuracy=summary['accuracy'],device=str(device),original_benchmark_reproduced=key in old)
        np.savez_compressed(percase_dir/(key+'.npz'),truth=np.concatenate(all_y),prediction=np.concatenate(all_p),offsets=offsets)
        pd.DataFrame(rows).to_csv(percase_dir/(key+'.csv'),index=False);save(metric_path,result);results.append(result)
        print('SCOPE_COMPLETE',key,'rivet',combined,flush=True)
    for s in specs:
        key=s['key']
        if args.only and key!=args.only:continue
        norm=base;config=dict(cfg)
        if key=='abl_with_edge_counts':
            with np.load(ck2/'abl_with_edge_counts_stats.npz') as z:norm={k:z[k] for k in z.files}
        elif key=='abl_no_position':norm=fit_norm_for_cols(train,[c for c in base['feature_cols'].tolist() if c not in ['axisPositionAbs','radialDistance']])
        kind=s['model'];node_dim=len(norm['feature_cols'])
        if kind=='nnconv':
            if key=='abl_k2_layers':model=TwoLayerNNConvGNN(node_dim,6,64,192,.1)
            else:
                if key=='abl_k3_layers':config['num_layers']=3
                model=create_model(norm,config)
        elif kind=='mlp_46d':model=MLP46D(46,64,4,192,.1)
        elif kind=='aagnet_adapted':model=AAGNetAdapted(46,6,64,3,192,.1)
        else:model=StandardGNN4L({'gcn_4l':'gcn','graphsage_4l':'sage','gatv2_4l':'gatv2'}[kind],46,64,4,192,.1)
        model.load_state_dict(torch.load(s['checkpoint'],map_location='cpu',weights_only=True),strict=True);model=model.to(device);model.eval()
        run_predictions(key,model,norm,key=='abl_no_edge_attrs');del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    if not args.only and not args.trained_extra:
        run_predictions('all_background',lambda f:np.zeros(len(f),dtype=int))
        for key in ['rule_area','rule_area_fixed1e4']:
            metadata=old[key]['extra'];tr=metadata.get('best_tr',metadata.get('fixed_tr'));ts=metadata['best_ts']
            run_predictions(key,lambda f,tr=tr,ts=ts:np.where(f.relativeArea.to_numpy()<=tr,1,np.where(f.relativeArea.to_numpy()<=ts,2,0)))
        weights=compute_class_weights(build_graphs(train,base,edge_direction='legacy'),3,5.).numpy()[train.label.to_numpy(dtype=int)]
        for key,columns,depth,categorical in [('rule_area_surftype_tree',['relativeArea','surfaceType'],5,[False,True]),('rule_geom_tree',['relativeArea','surfaceType','compactness','normalized_area'],6,[False,True,False,False])]:
            def features(frame):
                f=frame.copy();f['normalized_area']=f.area.abs()*f.normalizationScale**2;return f[columns].to_numpy(dtype=float)
            tree=WeightedCART(max_depth=depth,min_samples_leaf=10,is_categorical=categorical).fit(features(train),train.label.to_numpy(),weights)
            run_predictions(key,lambda f:tree.predict(features(f)))
        ref=next(r for r in results if r['key']=='nnconv_frozen')['rivet'];assert (ref['tp'],ref['fp'],ref['fn'])==(6434,27,796)
        save(outputs/'summary.json',dict(status='COMPLETED',protocol_sha256=sha(spec_file),models=results,
           reference_rivet_f1=round(ref['f1'],4),shared_rivet_targets=7230,original_cosmetic_targets=812))
    elif args.trained_extra and not args.only:
        save(outputs/'summary.json',dict(status='COMPLETED',protocol_sha256=sha(spec_file),models=results,
           shared_rivet_targets=7230,original_cosmetic_targets=812))

if __name__=='__main__':main()
