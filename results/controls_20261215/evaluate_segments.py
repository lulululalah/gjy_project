"""Paired evaluation using the published class-specific graph order and all face IDs."""
from segment_graph import *
from recognition.model import create_model
from recognition.predict import compute_metrics
from evaluate_scope import counts
from train_segments import TAG
torch.set_num_threads(3)
F=O/'training'/TAG
ref=R/'model/final_detection_model'
test=pd.read_csv(R/'data/splits/test.csv')
reference=BASE/'scope_evaluation'
expected=np.load(reference/'per_case/nnconv_frozen.npz')
order=pd.read_csv(reference/'per_case/nnconv_frozen.csv')
def cases():
    for n,g in test.groupby('model_name',sort=True):
        yield n,idx[n],g.sort_values('id').reset_index(drop=True)
    for c in read(BASE/'rivet_cohort/index.json')['cases']:
        path=R/c['features'];binding=read(R/c['binding'])
        assert sha(path)==binding['inputs'][path.name]
        frame=pd.read_csv(path).sort_values('id').reset_index(drop=True)
        frame['label']=frame.id.isin(c['rivet_face_ids']).astype(int)
        yield c['key'],c['key'],frame
def prepare(f):
    with np.load(f/'stats.npz',allow_pickle=True) as a:
        norm={k:a[k] for k in ['mean','std','edge_mean','edge_std','feature_cols','edge_attr_cols']}
    cfg=dict(hidden_dim=64,num_layers=4,adapter_dim=192,dropout=.1,local_only=True,preserve_local_geometry=False)
    model=create_model(norm,cfg)
    model.load_state_dict(torch.load(f/'model.pth',map_location='cpu',weights_only=True))
    assert sum(p.numel() for p in model.parameters())==291143
    return norm,model.eval()
def score(p,y):
    classes,summary=compute_metrics(y[:26420],p[:26420])
    return dict(rivet=counts(y,p),cosmetic=counts(y[:26420],p[:26420],2),original=summary)
def evaluate():
    finished=read(F/'complete.json')
    for name,h in finished['outputs'].items():assert sha(F/name)==h
    assert finished['updates']==10800 and finished['initial_state_sha256']==read(ref/'training_record/training_complete.json')['initial_state_sha256']
    assert read(F/'partition_inventory.json')==read(ref/'training_record/local_partition_summary.json')['per_aircraft']
    n0,m0=prepare(ref);n1,m1=prepare(F)
    for k in ['mean','std','feature_cols','edge_attr_cols']:np.testing.assert_array_equal(n0[k],n1[k])
    outputs=[];details=[]
    for j,(name,key,df) in enumerate(cases()):
        assert name==order.key.iloc[j]
        sl=slice(*expected['offsets'][j:j+2])
        y=df.label.to_numpy()
        assert np.array_equal(y,expected['truth'][sl])
        g=single(df,n0)
        pack=numerical(df,key)
        with torch.inference_mode():
            p0=m0(g).argmax(1).numpy()
            assert np.array_equal(p0,expected['prediction'][sl]),('reference mismatch',name)
            p1=m1(assign(g,pack,n1)).argmax(1).numpy()
        details.append(dict(**pack[2],rivet=counts(y,p1),cosmetic=counts(y,p1,2) if j<25 else None))
        outputs.append(p1)
        if j%12==0:print(j,name,flush=True)
    assert len(outputs)==146
    y=expected['truth'];assert len(y)==155682 and sum(y==1)==7230 and sum(y[:26420]==2)==812
    p=np.concatenate(outputs)
    result=score(p,y)
    assert result['original']['confusion']==read(F/'metrics.json')['summary']['confusion']
    np.savez_compressed(O/'paired_predictions.npz',truth=y,segment=p,pooled=expected['prediction'],offsets=expected['offsets'])
    summary=dict(segments=result,pooled=score(expected['prediction'],y),updates=10800,seed=123,
        test_graphs=len(outputs),segment_sha256=sha(F/'model.pth'),reference_sha256=sha(ref/'model.pth'),
        by_split={s:{k:sum(x[k] for x in read(O/(s+'_edges.json'))) for k in ['faces','pairs','segments','multi_pairs']} for s in ['train','test']})
    save(O/'segment_details.json',details);save(O/'segment_summary.json',summary)
    print(summary)
if __name__=='__main__':evaluate()
