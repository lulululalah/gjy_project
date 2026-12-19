"""Export every timing and independently reproduce the paired test from the execution log."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    summary = read(HERE/'verified_summary.json')
    batch = read(ROOT/'results/single_pass_batch_20261219/mesh_summary.json')
    assert summary['attempted_workers'] == 176
    rows = []
    for item in read(HERE/'execution_records.json'):
        record = read(ROOT/item['record'])
        job = record['job']
        row = dict(**job, status=record['status'], record=item['record'])
        if record['status'] == 'SUCCESS':
            assert record['mesh_seconds_median'] == record['runs'][0]['mesh_seconds']
            row.update(seconds=record['mesh_seconds_median'], triangles=record['runs'][0]['triangle_count'])
        rows.append(row)
    raw = pd.DataFrame(rows)
    raw.to_csv(HERE/'trials.csv', index=False, encoding='utf-8-sig')
    medium = {x['id']:x for x in summary['per_case'] if x['level']=='medium'}
    by_aircraft = []
    for case in batch['cases']:
        i = case['id']
        entry = {k:case[k] for k in ('id','name','complete_pair','original_status','simplified_status')}
        entry['timed'] = i in medium
        if i in medium:
            entry['group'] = medium[i]['group']
            for v in ['original','simplified']:
                runs = raw[(raw.id==i)&(raw.level=='medium')&(raw.variant==v)].sort_values('repeat')
                assert runs.repeat.tolist() == [1,2,3] and (runs.status=='SUCCESS').all()
                for k,sec in enumerate(runs.seconds,1):
                    entry[f'{v}_s{k}'] = sec
                entry[v+'_median_s'] = runs.seconds.median()
                assert entry[v+'_median_s'] == medium[i][v]['median_mesh_seconds']
                assert (runs.triangles==case[v+'_triangle_count']).all()
            entry['change_s'] = entry['simplified_median_s'] - entry['original_median_s']
            entry['change_percent'] = 100*entry['change_s']/entry['original_median_s']
        by_aircraft.append(entry)
    frame = pd.DataFrame(by_aircraft)
    frame.to_csv(HERE/'timing_by_aircraft.csv', index=False, encoding='utf-8-sig')
    changes = frame[frame.timed].change_percent
    q = summary['levels']['medium']['quantities']['median_mesh_seconds']
    assert np.isclose(changes.mean(),-q['reduction_percent']['mean'])
    x = frame.groupby('group').change_s.mean()
    x = x[x!=0]
    ranks = 2*x.abs().rank()
    dist = Counter({0:1})
    for rank in ranks.astype(int):
        dist += Counter({n+rank:count for n,count in dist.items()})
    observed = min(ranks[x>0].sum(),ranks[x<0].sum())
    p = min(1.,2*sum(v for n,v in dist.items() if n<=observed)/2**len(x))
    assert p == q['group_signed_rank']['p_two_sided']
    stats = dict(pairs=len(changes), groups=len(x), faster=int((changes<0).sum()), slower=int((changes>0).sum()),
        original_s=frame.original_median_s.mean(), simplified_s=frame.simplified_median_s.mean(),
        mean_change_percent=changes.mean(), minimum_change_percent=changes.min(), maximum_change_percent=changes.max(),
        median_change_percent=changes.median(), p=p, slower_ids=frame.loc[frame.change_percent>0,'id'].tolist(),
        native_verified=summary['native_files_verified'], failures=summary['failures'],
        same_arrays=sum(x['arrays_identical'] for x in summary['frozen_figure_comparison']))
    (HERE/'timing.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(stats)


if __name__=='__main__':
    main()
