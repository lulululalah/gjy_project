"""Conditional, paired cluster-bootstrap intervals preserving all airframe variants."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'scope_evaluation'
manifest=json.loads((ROOT/'data/manifest.json').read_text());models=manifest['models']
by_name={m['model_name']:m['group_id'] for m in models};by_id={str(m['dataset_id']).zfill(3):m['group_id'] for m in models}
summary=json.loads((OUT/'summary.json').read_text());groups=sorted({by_name[c['model_name']] for c in summary['models'][0]['case_metadata'] if c['scope']=='original'})
lookup={g:i for i,g in enumerate(groups)};rng=np.random.default_rng(20261214);indices=rng.integers(0,len(groups),size=(10000,len(groups)))
results=[];samples={}
for model in summary['models']:
    key=model['key'];cos=np.zeros((len(groups),3),dtype=int);rivet=np.zeros_like(cos)
    with np.load(OUT/'per_case'/(key+'.npz')) as z:y=z['truth'];p=z['prediction'];offsets=z['offsets']
    for i,case in enumerate(model['case_metadata']):
        group=by_name[case['model_name']] if case['scope']=='original' else by_id[case['dataset_id']]
        true=y[offsets[i]:offsets[i+1]];pred=p[offsets[i]:offsets[i+1]]
        for label,array in [(1,rivet),(2,cos)]:
            if label==2 and case['scope']!='original':continue
            array[lookup[group]]+=[int(((true==label)&(pred==label)).sum()),int(((true!=label)&(pred==label)).sum()),int(((true==label)&(pred!=label)).sum())]
    row=dict(model=key)
    for name,array in [('rivet',rivet),('cosmetic',cos)]:
        sampled=array[indices].sum(axis=1);denom=2*sampled[:,0]+sampled[:,1]+sampled[:,2]
        values=np.divide(2*sampled[:,0],denom,out=np.zeros(len(denom)),where=denom>0)
        ci=np.quantile(values,[.025,.975]).tolist();row[name+'_f1_ci95']=ci;samples[key+'_'+name]=values
        total=array.sum(axis=0);point=2*total[0]/(2*total[0]+total[1]+total[2])
        assert abs(point-model[name]['f1'])<1e-12
    results.append(row)
contrasts=[]
for other in ['gatv2_4l','mlp_46d']:
    delta=samples['nnconv_frozen_cosmetic']-samples[other+'_cosmetic']
    ref=next(m for m in summary['models'] if m['key']=='nnconv_frozen')['cosmetic']['f1']
    other_point=next(m for m in summary['models'] if m['key']==other)['cosmetic']['f1']
    contrasts.append(dict(contrast='NNConv - '+other,point=ref-other_point,ci95=np.quantile(delta,[.025,.975]).tolist()))
result=dict(status='COMPLETED',clusters=len(groups),groups=groups,resamples=10000,seed=20261214,
    unit='airframe group; all models and probe variants of a group remain together',models=results,paired_cosmetic_contrasts=contrasts,
    scope='Conditional on the retained trained weights and corpus; does not include training-seed or development-selection uncertainty.',
    predictions_summary_sha256=hashlib.sha256((OUT/'summary.json').read_bytes()).hexdigest())
(OUT/'group_bootstrap.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(clusters=len(groups),contrasts=contrasts),indent=2))
