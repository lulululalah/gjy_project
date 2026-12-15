"""Independently recompute pooled fields from individual segments before comparison."""
from segment_graph import *
from evaluate_segments import cases,expected,order
from collections import defaultdict
def audit(key,g):
    s=read_segments(key)
    rep=numerical(g,key)[-1]
    maxerr=np.zeros(6);maxratio=0.
    for u,v in zip(g.itertuples(index=False),s.itertuples(index=False)):
        if not v.neighbors:continue
        one=defaultdict(list)
        for neighbor,row in zip(v.neighbors.split(),zip(*[getattr(v,k).split() for k in EDGE_ATTR_COLS])):
            one[int(neighbor)].append(list(map(float,row)))
        for nb,z in zip(tokens(u.neighbors),zip(*[tokens(getattr(u,k)) for k in EDGE_ATTR_COLS])):
            z=list(map(float,z))
            a=one[int(nb)]
            t,ratio,typ,length,mean,std=a[0]
            for ti,ri,ty,li,mi,si in a[1:]:
                assert ri==ratio and ty==typ
                if ti!=t:t=0.
                total=length+li
                if total>1.e-7:
                    m=(length*mean+li*mi)/total
                    var=(length*(std**2+(mean-m)**2)+li*(si**2+(mi-m)**2))/total
                    std=var**.5;mean=m
                length=total
            got=[t,ratio,typ,length,mean,std]
            assert z[:3]==got[:3],(key,u.id,nb,z,got)
            for k in (3,4,5):
                maxerr[k]=max(maxerr[k],abs(got[k]-z[k]))
                if k==3 and z[k]:maxratio=max(maxratio,abs(got[k]/z[k]-1))
    return dict(**rep,maximum_length_relative_error=maxratio,maximum_mean_error=maxerr[4],maximum_sd_error=maxerr[5])
if __name__=='__main__':
    results=[]
    train=pd.read_csv(R/'data/splits/train.csv')
    graphs=[(idx[n],g) for n,g in train.groupby('model_name',sort=True)]
    for j,(name,key,g) in enumerate(cases()):
        assert name==order.key.iloc[j]
        sl=slice(*expected['offsets'][j:j+2])
        assert np.array_equal(g.label.to_numpy(),expected['truth'][sl])
        graphs.append((key,g))
    for key,g in graphs:
        result=audit(key,g)
        results.append(result)
        if len(results)%20==0:print('audit',len(results),key,flush=True)
    assert len(results)==221
    df=pd.DataFrame(results);df.to_csv(O/'pooling_reproduction.csv',index=False)
    print(df.iloc[:,5:].max())
    assert (df.maximum_length_relative_error<=1.2e-5).all() and (df.maximum_mean_error<3.e-5).all() and (df.maximum_sd_error<3.e-5).all()
    print('verified')
