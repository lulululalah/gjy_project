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
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
sys.path[:0]=[str(BASE),str(R/'python')]
import numpy as np
import pandas as pd
import torch
from recognition.graph import build_graph, EDGE_ATTR_COLS
from recognition.train_scratch import fit_normalization
from collections import Counter
idx={a['model_name']:a['dataset_id'] for a in csv.DictReader((R/'data/index.csv').open(encoding='utf-8-sig'))}
def read_segments(key):
    rec=O/'segments'/(key+'.json')
    path=rec.with_suffix('.csv')
    if not rec.exists():raise FileNotFoundError(rec)
    assert read(rec)['csv']==sha(path)
    return pd.read_csv(path,dtype={k:str for k in ['neighbors']+EDGE_ATTR_COLS},keep_default_na=False)
def tokens(v):
    if pd.isna(v):return []
    return str(v).split()
def numerical(g,key):
    seg=read_segments(key)
    assert np.array_equal(g.id,seg.id),(key,len(g),len(seg))
    for c in ['area','centerX','centerY','centerZ','surfaceType']:
        np.testing.assert_allclose(g[c],seg[c],rtol=2e-6,atol=1e-10,err_msg=key+' '+c)
    lookup={int(i):k for k,i in enumerate(g.id)}
    src=[];dst=[];values=[];pairs=0;multi=0;maxseg=0
    # Keep each node and the direction of every adjacency. Only parallel edges change.
    for i,(u,v) in enumerate(zip(g.itertuples(index=False),seg.itertuples(index=False))):
        orig=[int(a) for a in tokens(u.neighbors)]
        ne=[int(a) for a in tokens(v.neighbors)]
        assert list(dict.fromkeys(ne))==orig,(key,i,orig,ne)
        if not ne:continue
        pairs+=len(orig)
        multiplicity=Counter(ne)
        multi+=sum(m>1 for m in multiplicity.values())
        maxseg=max(maxseg,max(multiplicity.values()))
        cols=[[float(z) for z in getattr(v,c).split()] for c in EDGE_ATTR_COLS]
        assert all(len(z)==len(ne) for z in cols)
        lengths=dict.fromkeys(orig,0.)
        for j,nb in enumerate(ne):
            lengths[nb]+=cols[3][j]
            src.append(i);dst.append(lookup[nb])
        pooled=[float(a) for a in tokens(u.shared_edge_lengths)]
        assert len(pooled)==len(orig)
        for b,x in zip(orig,pooled):
            if abs(lengths[b]-x)>1.2e-5*max(abs(x),abs(lengths[b]))+1e-12:
                raise ValueError((key,i,b,lengths[b],x))
        cols[3]=[s*u.normalizationScale for s in cols[3]]
        values.extend(zip(*cols))
    a=np.asarray(values,dtype=np.float64).reshape(-1,6)
    assert np.isfinite(a).all()
    return np.asarray([src,dst],dtype=np.int64),a,dict(key=key,faces=len(seg),pairs=pairs,segments=len(src),multi_pairs=multi,max_parallel=maxseg)
def assign(graph,pack,norm):
    edges,raw,_=pack
    graph.edge_index=torch.from_numpy(edges).long()
    graph.edge_attr=(torch.tensor(raw,dtype=torch.float32)-torch.tensor(norm['edge_mean'],dtype=torch.float32))/torch.tensor(norm['edge_std'],dtype=torch.float32)
    assert graph.x.shape[1]==46 and graph.edge_attr.shape[1]==6 and torch.isfinite(graph.edge_attr).all()
    return graph
def single(g,norm,key=None):
    graph=build_graph(g,norm['mean'],norm['std'],norm['edge_mean'],norm['edge_std'],norm['feature_cols'].tolist(),edge_direction='legacy')
    if key is None:return graph
    return assign(graph,numerical(g,key),norm)
if __name__=='__main__':
    frame=pd.concat([pd.read_csv(R/f'data/splits/{s}.csv') for s in ['train','test']])
    for name,g in frame.groupby('model_name'):
        key=idx[name]
        if (O/'segments'/(key+'.json')).exists():
            print(numerical(g,key)[-1])
