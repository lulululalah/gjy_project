"""Sample native trimmed CAD surfaces with verified native projection queries."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'geometry'
OUT.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT/'python'))
from geometry.measure import load_step
from geometry.surface_distance import NativeSurfaceIndex
from cad.rivets import mapped,bounds
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.TopAbs import TopAbs_IN,TopAbs_ON,TopAbs_VERTEX
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.gp import gp_Pnt2d,gp_Pnt

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(temporary,p)
def payload(p):
    data=p.read_bytes();return hashlib.sha256(data[data.index(b'DATA;'):]).hexdigest()
def save_npz(path,**data):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**data)
    os.replace(temporary,path)

def sample_hash(**arrays):
    digest=hashlib.sha256()
    for name,array in sorted(arrays.items()):
        value=np.asarray(array);digest.update(name.encode());digest.update(value.dtype.str.encode())
        digest.update(json.dumps(value.shape).encode());digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()

def protocol():
    path=ROOT/'results/single_pass_batch_20261219/cad/summary.json'
    assert sha(path)==json.loads((OUT.parent/'protocol.json').read_text())['cad_summary_sha256']
    manifest=json.loads((ROOT/'data/manifest.json').read_text());ids={m['model_name']:m['dataset_id'] for m in manifest['models']}
    cases=[dict(id=ids[r['model_name']],name=r['model_name'],original=r['original'],simplified=r['final']) for r in json.loads(path.read_text())]
    assert len(cases)==25 and all((path.parent in (ROOT/c['simplified']['path']).parents) for c in cases)
    spec=dict(protocol_id='native-cad-sampled-deviation-v10-20261219',cad_summary_sha256=sha(path),cases=cases,
      code_sha256=sha(ROOT/'python/geometry/surface_distance.py'),worker_sha256=sha(Path(__file__)),
      grid=dict(coarse=[.15,.5,.85],fine=[.15,.325,.5,.675,.85],domain='trimmed native face, IN/ON classification; native vertices only as a recorded fallback'),
      query='Trim-checked Grad/Tree native surface candidates, bounded UV least-squares refinement and native face/boundary extrema, with conservative AABB pruning. Every source sample is checked for zero self-distance within max(1e-8D,1e-7).',
      labels_sha256=sha(ROOT/'data/splits/test.csv'),
      normalization='Original B-Rep bounding-box diagonal D',near_feature_zone='Union of balls at original labelled face centroids, radius max(2 sqrt(area/pi), 0.005D)',
      interpretation='Finite parameter-grid surface samples, not a certified continuous Hausdorff bound or a CFD acceptance test.')
    target=OUT/'protocol.json'
    if target.exists():assert json.loads(target.read_text())==spec
    else:save(target,spec)
    return spec

def sample_shape(shape):
    faces=mapped(shape);points=[];face_ids=[];coarse=[];fallback=[]
    fractions=np.linspace(.15,.85,5)
    for fid in range(1,faces.Size()+1):
        face=topods.Face(faces.FindKey(fid));surface=BRepAdaptor_Surface(face);u0,u1,v0,v1=breptools.UVBounds(face);before=len(points)
        if np.isfinite([u0,u1,v0,v1]).all():
            for i,a in enumerate(fractions):
                for j,b in enumerate(fractions):
                    u=u0+(u1-u0)*a;v=v0+(v1-v0)*b
                    if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),1e-7).State() not in [TopAbs_IN,TopAbs_ON]:continue
                    p=surface.Value(u,v);points.append([p.X(),p.Y(),p.Z()]);face_ids.append(fid);coarse.append(i%2==0 and j%2==0)
        if len(points)==before:
            fallback.append(fid);vertices=mapped(face,TopAbs_VERTEX)
            for index in range(1,vertices.Size()+1):
                point=BRep_Tool.Pnt(topods.Vertex(vertices.FindKey(index)))
                points.append([point.X(),point.Y(),point.Z()]);face_ids.append(fid);coarse.append(True)
    return np.asarray(points),np.asarray(face_ids),np.asarray(coarse),fallback

def describe(values,D):
    if not len(values):return None
    return dict(n=len(values),mean=float(values.mean()),p95=float(np.quantile(values,.95)),maximum=float(values.max()),
       mean_over_D=float(values.mean()/D),p95_over_D=float(np.quantile(values,.95)/D),maximum_over_D=float(values.max()/D))

def run_case(case,spec):
    folder=OUT/case['id'];folder.mkdir(exist_ok=True);report=folder/'result.json'
    paths={v:ROOT/case[v]['path'] for v in ['original','simplified']}
    for v,p in paths.items():assert sha(p)==case[v]['sha256']
    if report.exists():
        old=json.loads(report.read_text());assert old['protocol_sha256']==sha(OUT/'protocol.json')
        if old['status']=='COMPLETED':return old
    if payload(paths['original'])==payload(paths['simplified']):
        result=dict(id=case['id'],name=case['name'],status='COMPLETED',protocol_sha256=sha(OUT/'protocol.json'),
          exact_step_data_identity=True,maximum_over_D=0.,reason='Identical complete STEP DATA sections, including topology and geometry.')
        save(report,result);print('GEOMETRY_IDENTITY',case['id'],flush=True);return result
    shapes={v:load_step(p) for v,p in paths.items()};box=bounds(shapes['original']);D=float(np.linalg.norm(box[1]-box[0]))
    truth=pd.read_csv(ROOT/'data/splits/test.csv');truth=truth[(truth.model_name==case['name'])&(truth.label>0)]
    centers=truth[['centerX','centerY','centerZ']].to_numpy();radii=np.maximum(2*np.sqrt(np.abs(truth.area.to_numpy())/np.pi),.005*D)
    result=dict(id=case['id'],name=case['name'],status='RUNNING',protocol_sha256=sha(OUT/'protocol.json'),original_diagonal=D,
      step_sha256={v:sha(p) for v,p in paths.items()},directions={})
    indices={v:NativeSurfaceIndex(shapes[v],max(1e-9*D,1e-9)) for v in shapes}
    for source,target in [('original','simplified'),('simplified','original')]:
        cache=folder/(source+'_samples.npz')
        if cache.exists():
            with np.load(cache) as z:points=z['points'];face_ids=z['face_ids'];coarse=z['coarse'];near=z['near'];distances=z['distances'];fallback=z['fallback'].tolist()
        else:
            points,face_ids,coarse,fallback=sample_shape(shapes[source]);distances=np.full(len(points),np.nan)
            near=np.zeros(len(points),dtype=bool)
            for start in range(0,len(points),1000):
                if len(centers):near[start:start+1000]=np.any(np.linalg.norm(points[start:start+1000,None,:]-centers[None,:,:],axis=2)<=radii[None,:],axis=1)
            save_npz(cache,points=points,face_ids=face_ids,coarse=coarse,near=near,distances=distances,fallback=fallback)
        digest=sample_hash(points=points,face_ids=face_ids,coarse=coarse,near=near,fallback=np.asarray(fallback))
        check_path=folder/(source+'_selfcheck.json')
        if check_path.exists():
            self_check=json.loads(check_path.read_text(encoding='utf-8'))
            assert self_check['protocol_sha256']==sha(OUT/'protocol.json')
        else:
            own=indices[source];maximum=0.;fallback_queries=0
            for point,face_id in zip(points,face_ids):
                distance=own._surface_distance(int(face_id)-1,gp_Pnt(*map(float,point)))
                if distance>max(1e-8*D,1e-7):
                    distance=own.distance(point);fallback_queries+=1
                maximum=max(maximum,distance)
                assert distance<=max(1e-8*D,1e-7),('Nonzero self-distance',case['id'],source,int(face_id),distance)
            self_check=dict(protocol_sha256=sha(OUT/'protocol.json'),points=len(points),maximum=maximum,
                maximum_over_D=maximum/D,boundary_fallback_queries=fallback_queries,sample_payload_sha256=digest)
            save(check_path,self_check)
        started=time.perf_counter()
        if np.isnan(distances).any():
            index=indices[target]
            for count,i in enumerate(np.flatnonzero(np.isnan(distances)),1):
                distances[i]=index.distance(points[i])
                if count%250==0:
                    save_npz(cache,points=points,face_ids=face_ids,coarse=coarse,near=near,distances=distances,fallback=fallback)
                    save(folder/'status.json',dict(id=case['id'],source=source,done=int(np.isfinite(distances).sum()),total=len(points)))
            save_npz(cache,points=points,face_ids=face_ids,coarse=coarse,near=near,distances=distances,fallback=fallback)
        assert np.isfinite(distances).all() and (distances>=0).all()
        result['directions'][source+'_to_'+target]=dict(
          grid3=describe(distances[coarse],D),grid5=describe(distances,D),
          near_features_grid5=describe(distances[near],D),far_background_grid5=describe(distances[~near],D),
          sampled_faces=len(set(face_ids.tolist())),total_faces=mapped(shapes[source]).Size(),
          self_distance_check=self_check,
          vertex_fallback_faces=fallback,cache_sha256=sha(cache),query_seconds_this_invocation=time.perf_counter()-started)
        save(report,result);print('GEOMETRY_DIRECTION',case['id'],source,'samples',len(points),'max/D',distances.max()/D,flush=True)
    result['status']='COMPLETED';result['maximum_over_D']=max(r['grid5']['maximum_over_D'] for r in result['directions'].values());save(report,result)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case');parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    spec=protocol()
    if args.worker:
        case=next(c for c in spec['cases'] if c['id']==args.case);run_case(case,spec);return
    from concurrent.futures import ThreadPoolExecutor,as_completed
    outcomes={}
    def run(case):
        with (OUT/(case['id']+'.log')).open('a',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__)), '--worker','--case',case['id']],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError((case['id'],(OUT/(case['id']+'.log')).read_text(errors='replace')[-2000:]))
        row=json.loads((OUT/case['id']/'result.json').read_text())
        assert row['status']=='COMPLETED' and row['protocol_sha256']==sha(OUT/'protocol.json')
        return row

    assert json.loads((OUT.parent/'status.json').read_text())['status']=='WORKERS_COMPLETED'
    with ThreadPoolExecutor(max_workers=5) as pool:
        cases=sorted(spec['cases'],key=lambda c:c['id'] not in ('069','029','036','030','076'))
        for item in as_completed([pool.submit(run,c) for c in cases]):
            row=item.result()
            outcomes[row['id']]=row
            save(OUT/'summary.json',dict(status='COMPLETED' if len(outcomes)==25 else 'RUNNING',
                cases=[outcomes[c['id']] for c in spec['cases'] if c['id'] in outcomes],protocol_sha256=sha(OUT/'protocol.json')))
            print('GEOMETRY_CASE_COMPLETE',row['id'],len(outcomes),flush=True)

if __name__=='__main__':main()
