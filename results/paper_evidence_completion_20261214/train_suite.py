"""Frozen, resumable follow-up experiments; never writes to the official bundle."""
from __future__ import annotations
from pathlib import Path
import argparse,copy,hashlib,json,math,os,random,shutil,sys,time
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'python'))
sys.path.insert(0,str(ROOT/'work/jcde_revision_20261213/stage1_baselines'))
from recognition.graph import backward_graph_batch,compute_class_weights
from recognition.local import BalancedLocalBatchSampler,make_local_graphs
from recognition.budget_sampler import FullGraphBudgetSampler
from recognition.model import create_model,categorical_loss
from recognition.train_scratch import SCRATCH_CONFIG,build_graphs,fit_normalization,fit_surface_area_scale,synchronise,state_hash
from recognition.predict import compute_metrics,validate_predictions
from run_stage1_baselines import MLP46D,StandardGNN4L

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(temp,p)
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def job_plan():
    jobs=[]
    for model in ['nnconv','gatv2','mlp']:
        for seed in [456,789]:jobs.append(dict(tag=f'{model}_seed{seed}',model=model,seed=seed,epochs=200,split='fixed'))
    for kind in ['no_class_weights','no_rivet_penalty','no_area_penalty']:
        jobs.append(dict(tag=kind,model='nnconv',seed=123,epochs=200,split='fixed',loss_variant=kind))
    jobs.append(dict(tag='full_graph_update_matched',model='nnconv',seed=123,epochs=1080,split='fixed',full_graph=True,target_updates=10800))
    for fold in range(5):
        for model in ['nnconv','gatv2','mlp']:
            jobs.append(dict(tag=f'cv{fold}_{model}',model=model,seed=123,epochs=200,split='cv',fold=fold))
    return jobs

def protocol():
    files=['data/splits/train.csv','data/splits/test.csv','data/manifest.json',
      'model/final_detection_model/model.pth','model/final_detection_model/stats.npz',
      'work/jcde_revision_20261213/stage2b_cv_multiseed/grouped_5fold_assignment.json']
    sources=['python/recognition/model.py','python/recognition/graph.py','python/recognition/local.py',
      'python/recognition/train_scratch.py','python/recognition/encoder.py',
      'work/jcde_revision_20261213/stage1_baselines/run_stage1_baselines.py']
    sources=[p for p in sources if (ROOT/p).exists()]
    spec=dict(schema_version=1,created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
      purpose='Post-development sensitivity and repeatability assessment of the frozen recipe; not a newly untouched independent test.',
      jobs=job_plan(),inputs={p:sha(ROOT/p) for p in files},sources={p:sha(ROOT/p) for p in sources},
      fixed_recipe=dict(core_size=20,hops=4,epochs=200,batch_size=51,micro_batch_size=8,learning_rate=.001,
       weight_decay=.0001,gradient_clip=2.,normalization='fit on each training partition only',
       area_scale='99th percentile of training cosmetic face normalized areas only',
       class_weights='training-label counts only, inverse square root capped at 5 and mean-normalized',
       checkpoint='last epoch, no evaluation-based checkpoint or configuration selection'),
      budget_control=dict(local_updates=10800,full_graph_batch_size=8,full_graph_steps_per_epoch=10,
       full_graph_epochs=1080,matched_dimensions=['architecture','initial weights','optimizer update count','learning-rate sequence'],
       not_matched=['training-face exposures','floating-point work','wall-clock time'],
       historical_full_graph=dict(epochs=200,batch_size=8,updates=2000,incorrect_manuscript_updates=400)),
      multi_seed=dict(seeds=[123,456,789],seed123='reuse hash-verified frozen runs, do not substitute zero training time as a measured runtime'),
      cross_validation=dict(folds=5,scope='100-model corpus, whole airframe groups; all transformations fitted per training fold',
       interpretation='post-hoc grouped resampling of a previously developed recipe, not proof of development independence'))
    p=OUT/'protocol.json'
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        for key in ['jobs','inputs','sources','fixed_recipe','budget_control']:assert old[key]==spec[key],key
        return old
    save(p,spec)
    snap=OUT/'source_snapshot'
    for relative in sources:
        target=snap/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    return spec

def data_for(job):
    train=pd.read_csv(ROOT/'data/splits/train.csv');test=pd.read_csv(ROOT/'data/splits/test.csv')
    if job['split']=='fixed':return train,test
    both=pd.concat([train,test],ignore_index=True)
    assignment=json.loads((ROOT/'work/jcde_revision_20261213/stage2b_cv_multiseed/grouped_5fold_assignment.json').read_text())
    folds=assignment['folds'];names=set(folds[job['fold']]['model_names'])
    assert len(set().union(*(set(f['groups']) for f in folds)))==89
    assert sum(len(f['model_names']) for f in folds)==100
    assert all(not(set(a['groups'])&set(b['groups'])) for i,a in enumerate(folds) for b in folds[i+1:])
    tr=both[~both.model_name.isin(names)].copy().reset_index(drop=True)
    te=both[both.model_name.isin(names)].copy().reset_index(drop=True)
    manifest=json.loads((ROOT/'data/manifest.json').read_text());groups={r['model_name']:r['group_id'] for r in manifest['models']}
    assert not({groups[n] for n in tr.model_name}&{groups[n] for n in te.model_name})
    return tr,te

def run_job(job,spec):
    job=copy.deepcopy(job)
    budget_amendment=OUT/'full_graph_budget_amendment.json'
    if job.get('full_graph'):
        policy=json.loads(budget_amendment.read_text())
        assert policy['protocol_sha256']==sha(OUT/'protocol.json')
        assert policy['sampler_sha256']==sha(ROOT/'python/recognition/budget_sampler.py')
        job.update(epochs=policy['epochs'],full_graph_batches=policy['batches_per_epoch'])
    folder=OUT/'training'/job['tag'];folder.mkdir(parents=True,exist_ok=True)
    done=folder/'complete.json'
    if done.exists():
        old=json.loads(done.read_text());assert old['protocol_sha256']==sha(OUT/'protocol.json')
        for name,digest in old['outputs'].items():assert sha(folder/name)==digest,name
        print('REUSE',job['tag'],flush=True);return
    cfg={**SCRATCH_CONFIG,'seed':job['seed'],'epochs':job['epochs'],'local_only':True,
       'local_core_size':20,'local_hops':4,'batch_size':None if job.get('full_graph') else 51,'micro_batch_size':1 if job.get('full_graph') else 8,'edge_direction':'legacy'}
    cfg['cuda_memory_fraction']=json.loads((OUT/'cuda_allocator_amendment.json').read_text(encoding='utf-8'))['fraction']
    amendment=OUT/'baseline_microbatch_amendment.json'
    if job['model'] in ['gatv2','mlp']:
        policy=json.loads(amendment.read_text())
        assert policy['protocol_sha256']==sha(OUT/'protocol.json')
        cfg['micro_batch_size']=policy['micro_batch_size']
    if job.get('loss_variant')=='no_rivet_penalty':cfg['background_rivet_penalty']=0.
    if job.get('loss_variant')=='no_area_penalty':cfg['surface_area_penalty']=0.
    tr,te=data_for(job);norm=fit_normalization(tr,window_structure=False)
    cfg['surface_area_scale']=fit_surface_area_scale(tr,.99)
    graphs=build_graphs(tr,norm,edge_direction='legacy');test_graphs=build_graphs(te,norm,edge_direction='legacy')
    weights=compute_class_weights(graphs,3,5.)
    if job.get('loss_variant')=='no_class_weights':weights=torch.ones(3)
    if job.get('full_graph'):training=graphs;inventory=[]
    else:training,inventory=make_local_graphs(graphs,20,4)
    seed_all(job['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if job['model']=='nnconv':model=create_model(norm,cfg)
    elif job['model']=='gatv2':model=StandardGNN4L('gatv2',46,64,4,192,.1)
    elif job['model']=='mlp':model=MLP46D(46,64,4,192,.1)
    else:raise ValueError(job)
    initial=state_hash(model);model=model.to(device);weights=weights.to(device)
    if job['model']=='nnconv' and job['seed']==123:
        official=json.loads((ROOT/'model/final_detection_model/training_record/training_complete.json').read_text())
        assert initial==official['initial_state_sha256'],'Controlled seed123 runs must have the same initial weights.'
    generator=torch.Generator().manual_seed(job['seed'])
    if job.get('full_graph'):loader=DataLoader(training,batch_sampler=FullGraphBudgetSampler(training,job['full_graph_batches'],generator))
    else:loader=DataLoader(training,batch_sampler=BalancedLocalBatchSampler(training,51,generator))
    target_updates=job['epochs']*len(loader)
    if job.get('target_updates'):assert target_updates==job['target_updates']
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    save(folder/'run_spec.json',dict(job=job,configuration=cfg,protocol_sha256=sha(OUT/'protocol.json'),runner_sha256=sha(Path(__file__)),
      microbatch_amendment_sha256=sha(amendment) if job['model'] in ['gatv2','mlp'] else None,
      full_graph_amendment_sha256=sha(budget_amendment) if job.get('full_graph') else None,
      train_models=sorted(tr.model_name.unique()),test_models=sorted(te.model_name.unique()),
      train_faces=len(tr),test_faces=len(te),training_graphs=len(training),steps_per_epoch=len(loader),
      target_updates=target_updates,initial_state_sha256=initial,weights=weights.cpu().tolist(),
      normalization_sha256=hashlib.sha256(b''.join(norm[k].tobytes() for k in ['mean','std','edge_mean','edge_std'])).hexdigest()))
    np.savez_compressed(folder/'stats.npz',**norm,configuration_json=json.dumps(cfg))
    save(folder/'partition_inventory.json',inventory)
    start_epoch=1;updates=0;history=[];previous_seconds=0.
    checkpoint=folder/'resume.pth'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['protocol_sha256']==sha(OUT/'protocol.json')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng']);random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start_epoch=saved['epoch']+1;updates=saved['updates'];history=saved['history'];previous_seconds=saved['seconds']
    synchronise(device);start=time.perf_counter()
    for epoch in range(start_epoch,job['epochs']+1):
        model.train();total=0.;count_faces=0
        for batch in loader:
            # Exactly the reference's 200 epoch-binned LR values at the same update indices.
            reference_epoch=min(199,updates//54) if job.get('full_graph') else epoch-1
            factor=.1+.45*(1+math.cos(math.pi*reference_epoch/199))
            optimizer.param_groups[0]['lr']=.001*factor;optimizer.zero_grad(set_to_none=True)
            loss,count=backward_graph_batch(model,batch,lambda logits,g:categorical_loss(logits,g,weights,cfg),device,micro_batch_size=cfg['micro_batch_size'])
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);optimizer.step()
            updates+=1;total+=loss;count_faces+=count
        synchronise(device);elapsed=previous_seconds+time.perf_counter()-start
        assert count_faces==len(tr),'Each epoch must supervise every training face exactly once.'
        mean=total/count_faces
        if not math.isfinite(mean):raise ValueError('Non-finite training loss')
        row=dict(epoch=epoch,loss=mean,supervised_faces=count_faces,updates=updates,seconds=elapsed,learning_rate=optimizer.param_groups[0]['lr']);history.append(row)
        save(folder/'status.json',dict(status='TRAINING',job=job['tag'],**row))
        if epoch==1 or epoch%10==0 or epoch==job['epochs']:
            print(job['tag'],epoch,'/',job['epochs'],'loss',round(mean,6),'updates',updates,'seconds',round(elapsed,1),flush=True)
        if epoch%10==0 or epoch==job['epochs']:
            payload=dict(protocol_sha256=sha(OUT/'protocol.json'),epoch=epoch,updates=updates,model=model.state_dict(),optimizer=optimizer.state_dict(),
             generator=generator.get_state(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
             cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],history=history,seconds=elapsed)
            temp=folder/'resume.tmp.pth';torch.save(payload,temp);os.replace(temp,checkpoint)
            if device.type=='cuda':
                save(folder/'cuda_memory.json',dict(epoch=epoch,allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    note='Unused allocator cache released after atomic checkpoints; no model or optimiser state is changed.'))
                torch.cuda.empty_cache()
    assert updates==target_updates
    torch.save(model.state_dict(),folder/'model.pth');pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    model.eval();frames=[]
    with torch.no_grad():
        for graph in test_graphs:
            sub=te[te.model_name==graph.model_name].reset_index(drop=True)
            probs=model(graph.clone().to(device)).softmax(1).cpu().numpy()
            frames.append(pd.DataFrame(dict(model_name=graph.model_name,face_id=sub.id.astype(int),true_label=sub.label.astype(int),pred_label=probs.argmax(1),prob_0=probs[:,0],prob_1=probs[:,1],prob_2=probs[:,2])))
    pred=pd.concat(frames,ignore_index=True);validate_predictions(te,pred);pred.to_csv(folder/'predictions.csv',index=False)
    classes,summary=compute_metrics(pred.true_label,pred.pred_label)
    save(folder/'metrics.json',dict(job=job,classes=classes,summary=summary,updates=updates,training_seconds=history[-1]['seconds']))
    save(done,dict(status='COMPLETED',job=job,protocol_sha256=sha(OUT/'protocol.json'),initial_state_sha256=initial,
      final_state_sha256=state_hash(model),updates=updates,outputs={n:sha(folder/n) for n in ['model.pth','stats.npz','predictions.csv','history.csv','metrics.json','run_spec.json']}))
    for name,digest in spec['inputs'].items():assert sha(ROOT/name)==digest,name
    del model,optimizer;torch.cuda.empty_cache()
    print('COMPLETED',job['tag'],summary,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag');parser.add_argument('--protocol-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);spec=protocol()
    if args.protocol_only:print('Protocol frozen:',sha(OUT/'protocol.json'));return
    if torch.cuda.is_available():
        memory_policy=json.loads((OUT/'cuda_allocator_amendment.json').read_text(encoding='utf-8'))
        torch.cuda.set_per_process_memory_fraction(memory_policy['fraction'])
    jobs=[j for j in spec['jobs'] if j['split']=='fixed' and (not args.tag or j['tag']==args.tag)]
    assert jobs,'Unknown job'
    for job in jobs:run_job(job,spec)

if __name__=='__main__':main()
