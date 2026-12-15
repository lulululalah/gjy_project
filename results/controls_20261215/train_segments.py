"""Single controlled seed-123 fit. Reuse the matched-budget trainer without changing its source."""
from segment_graph import *
import train_suite as trainer
from recognition.local import breadth_first_order
from recognition.train_scratch import build_graphs as pooled_graphs
from recognition.train_scratch import fit_normalization as pooled_stats
TAG='one_edge_per_segment'
packs={}
def fit(train,window_structure=False):
    norm=pooled_stats(train,window_structure)
    assert norm['edge_attr_cols'].tolist()==EDGE_ATTR_COLS
    with np.load(R/'model/final_detection_model/stats.npz',allow_pickle=True) as frozen:
        for k in ['mean','std','edge_mean','edge_std']:
            np.testing.assert_allclose(norm[k],frozen[k],rtol=1e-7,atol=1e-9)
    values=[]
    for _,g in train.groupby('graph_id',sort=True):
        name=g.model_name.iloc[0]
        pack=numerical(g,idx[name])
        packs[name]=pack
        values.append(pack[1])
    assert len(packs)==75
    values=np.concatenate(values)
    norm['edge_mean']=values.mean(0)
    norm['edge_std']=values.std(0)+1e-6
    return norm
def construct(frame,norm,edge_direction='legacy'):
    graphs=pooled_graphs(frame,norm,edge_direction)
    inventory=[]
    for graph in graphs:
        n=graph.model_name
        pack=packs.get(n)
        if pack is None:pack=numerical(frame[frame.model_name==n],idx[n])
        assert graph.num_edges==pack[2]['pairs']
        before=breadth_first_order(graph)
        assign(graph,pack,norm)
        assert before==breadth_first_order(graph) and graph.num_edges==pack[2]['segments']
        inventory.append(pack[2])
    split={75:'train',25:'test'}[len(graphs)]
    save(O/(split+'_edges.json'),inventory)
    return graphs
if __name__=='__main__':
    trainer.OUT=O
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.6)
    trainer.fit_normalization=fit
    trainer.build_graphs=construct
    job=dict(tag=TAG,seed=123,model='nnconv',epochs=200,split='fixed',target_updates=10800)
    files=[Path(__file__),O/'segment_graph.py',BASE/'train_suite.py',R/'data/splits/train.csv',R/'data/splits/test.csv',
           R/'python/recognition/graph.py',R/'python/recognition/local.py',R/'python/recognition/model.py',R/'python/recognition/train_scratch.py',
           BASE/'rivet_cohort/index.json',R/'model/final_detection_model/model.pth']
    files.extend(O/'segments'/(key+'.json') for key in idx.values())
    spec=dict(job=job,inputs={f.relative_to(R).as_posix():sha(f) for f in files},
      treatment='One directed edge per unique shared topological segment and face order. Unchanged node inputs; edge statistics fitted to training segments only.',
      evaluation='All original test aircraft for cosmetics, same 146 graphs for rivets. Last checkpoint only.')
    if (O/'protocol.json').exists():assert read(O/'protocol.json')==spec
    else:save(O/'protocol.json',spec)
    shutil.copyfile(BASE/'cuda_allocator_amendment.json',O/'cuda_allocator_amendment.json')
    print('Training single segment control',flush=True)
    trainer.run_job(job,spec)
