"""Check fresh predictions, face transfers, exported STEP data and paired Gmsh files."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(ROOT/'work/gmsh_runtime_4_15_2')]
from geometry.gmsh_surface import extract_mesh, triangle_statistics
from recognition.predict import DEFAULT_BUNDLE, compute_metrics, sha256, validate_predictions


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def payload(item):
    data = (ROOT/item['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == item['sha256']
    return hashlib.sha256(data[data.index(b'DATA;'):]).hexdigest()


def verify_cad():
    records = read(HERE/'cad/summary.json')
    old = {r['model_name']:r for r in read(ROOT/'results/cosmetic_safety_fix_20261214/cad/summary.json')}
    replay = {r['aircraft']:r for r in read(ROOT/'results/single_pass_20261219/summary.json')['cases']}
    cases = {r['model_name']: r for r in read(ROOT/'results/gmsh_surface_25_20261214/protocol.json')['cases']}
    test = pd.read_csv(ROOT/'data/splits/test.csv')
    assert len(records) == 25 and set(old) == set(cases) == set(test.model_name) == set(replay)
    rows, predictions = [], []
    for record in records:
        name = record['model_name']
        directory = (ROOT/record['final']['path']).parent
        prior = old[name]
        assert record['complete'] and record['protocol_id'] == 'raw-three-class-cad-v10-single-pass'
        assert record['original'] == prior['original']
        for key in ('checkpoint_sha256','detector_sha256','route','reconstruction_profile'):
            assert record[key] == prior[key]
        trace = read(directory/'inference.json')
        assert trace['aircraft'] == name and trace['forward_shapes'] == [[record['original']['faces'],3]]
        assert trace['predictions_sha256'] == record['original_predictions_sha256'] == sha256(directory/'original.pred.csv')
        assert all('--predict' not in op['command'] for op in record['operations'])
        pred = pd.read_csv(directory/'original.pred.csv')
        assert 'true_label' not in pred and set(pred.model_name) == {name}
        predictions.append(pred)
        mapping = read(directory/'face_mapping.json')
        assert sha256(directory/'face_mapping.json') == record['mapping_sha256']
        assert set(map(int,mapping)) == set(pred.face_id[pred.pred_label == 2])
        assert len(set(mapping.values())) == len(mapping) == record['operator_candidates']
        selection = pd.read_csv(directory/'surface_candidates.csv')
        assert sha256(directory/'surface_candidates.csv') == record['operator_predictions_sha256']
        assert selection.face_id.tolist() == list(range(1,record['rivet_endpoint']['faces']+1))
        assert set(selection.face_id[selection.pred_label == 2]) == set(mapping.values())
        if record['rivet_outcome'] in ('complete','partial'):
            assert read(ROOT/record['rivet_validation'])['accepted']
        else:
            assert record['original']['sha256'] == record['rivet_endpoint']['sha256']
        if record['surface_operation_succeeded']:
            assert read(ROOT/record['surface_validation'])['accepted']
        else:
            assert record['final']['sha256'] == record['rivet_endpoint']['sha256']
        equal = {k:payload(record[k]) == payload(prior[k]) for k in ('rivet_endpoint','final')}
        gt = read(ROOT/'results/controls_20261215/cad'/directory.name/'record.json')
        reason = record.get('surface_rollback_reason','')
        if (directory/'fallback_timeout.json').exists():
            timeout = read(directory/'fallback_timeout.json')
            assert timeout['command'] == record['operations'][-1]['command']
            assert not record['surface_operation_succeeded']
            reason = 'Native fallback timed out after 180 s'
        elif record['surface_operation_succeeded'] is False and not reason:
            reason = 'No usable reconstruction'
        rows.append(dict(id=cases[name]['id'],name=cases[name]['name'],model_name=name,
                         forward_passes=len(trace['forward_shapes']),rivets=record['rivet_candidates'],
                         rivet_outcome=record['rivet_outcome'],
                         remaining=record['remaining_selected_rivet_faces'] if record['rivet_candidates'] else 0,
                         cosmetic=len(mapping),renumbered=sum(int(i)!=j for i,j in mapping.items()),
                         same_mapping=mapping == replay[name]['mapping'],
                         cosmetic_outcome={True:'accepted',False:'rejected',None:'none'}[record['surface_operation_succeeded']],
                         cosmetic_failure=reason,
                         original_faces=record['original']['faces'],after_rivets=record['rivet_endpoint']['faces'],
                         final_faces=record['final']['faces'],same_rivet_data=equal['rivet_endpoint'],
                         same_final_data=equal['final'],same_as_truth=payload(record['final'])==payload(gt['final'])))
    fresh = pd.concat(predictions, ignore_index=True)
    truth = test[['model_name','id','label']].rename(columns={'id':'face_id','label':'true_label'})
    joined = fresh.merge(truth,on=['model_name','face_id'],how='left',validate='one_to_one')
    validate_predictions(test,joined)
    reference = pd.read_csv(DEFAULT_BUNDLE/'evaluation/predictions.csv')
    validate_predictions(test,reference)
    keys = ['model_name','face_id']
    changed = (joined.set_index(keys).pred_label.sort_index()!=reference.set_index(keys).pred_label.sort_index()).sum()
    scores, recognition = compute_metrics(joined.true_label, joined.pred_label)
    df = pd.DataFrame(rows).sort_values('id')
    df.to_csv(HERE/'cad_results.csv',index=False,encoding='utf-8-sig')
    report = dict(protocol_id=records[0]['protocol_id'],aircraft=len(df), passes=int(df.forward_passes.sum()), changed_labels=int(changed),
                  recognition=recognition, classes=scores, rivets=dict(Counter(df.rivet_outcome)),
                  cosmetic=dict(Counter(df.cosmetic_outcome)), transferred=int(df.cosmetic.sum()),
                  renumbered=int(df.renumbered.sum()), reduced=int((df.final_faces<df.original_faces).sum()),
                  original_faces=int(df.original_faces.sum()), final_faces=int(df.final_faces.sum()),
                  agreement={col:int(df[col].sum()) for col in ('same_mapping','same_rivet_data','same_final_data','same_as_truth')},
                  checkpoint_sha256=records[0]['checkpoint_sha256'], detector_sha256=records[0]['detector_sha256'],
                  cad_summary_sha256=sha256(HERE/'cad/summary.json'))
    save('verification.json',report)
    print(report,flush=True)
    return df, records


def verify_mesh(df, records):
    import gmsh
    runs = read(HERE/'mesh_records.json')
    assert len(runs) == 50
    lookup = {r['model_name']:r for r in records}
    previous = {r['id']:r for r in read(ROOT/'results/gmsh_cosmetic_safe_20261214/summary.json')['cases']}
    cases = []
    gmsh.initialize(['verify','-nopopup'],readConfigFiles=False)
    gmsh.option.setNumber('General.Terminal',0)
    try:
        for row in df.itertuples():
            pair = {r['variant']:r for r in runs if r['id']==row.id}
            assert pair['original']['controls_sha256'] == pair['simplified']['controls_sha256']
            case = dict(id=row.id, name=row.name, complete_pair=all(v['status']=='SUCCESS' for v in pair.values()),
                        original_cad_faces=row.original_faces, simplified_cad_faces=row.final_faces,
                        same_controls=True, controls_sha256=pair['original']['controls_sha256'])
            for variant, r in pair.items():
                source = lookup[row.model_name]['original' if variant=='original' else 'final']
                path = ROOT/r['record']
                assert source['sha256'] == r['step_sha256'] == read(path)['step_sha256']
                case[variant+'_status'] = r['status']
                case[variant+'_record'] = r['record']
                case[variant+'_step'] = source['path']
                case[variant+'_step_sha256'] = source['sha256']
                if r['status'] != 'SUCCESS':
                    case[variant+'_error'] = read(path).get('error',read(path)['phase'])
                    continue
                assert sha256(path.with_suffix('.msh')) == r['msh_sha256']
                case[variant+'_msh'] = str(path.with_suffix('.msh').relative_to(ROOT))
                gmsh.clear()
                gmsh.open(str(path.with_suffix('.msh')))
                points, triangles, _ = extract_mesh(gmsh)
                with np.load(path.with_suffix('.npz')) as z:
                    np.testing.assert_array_equal(points,z['points'])
                    np.testing.assert_array_equal(triangles,z['triangles'])
                if previous[row.id]['complete_pair']:
                    old = ROOT/previous[row.id][variant+'_msh']
                    with np.load(old.with_suffix('.npz')) as baseline:
                        case[variant+'_same_arrays'] = (np.array_equal(points, baseline['points']) and
                                                         np.array_equal(triangles, baseline['triangles']))
                stats = triangle_statistics(points, triangles)
                for key, value in stats.items():
                    if value is None or isinstance(value,str):
                        assert value==r[key]
                    else:
                        assert np.isclose(value,r[key],rtol=1e-12,atol=1e-12)
                for key in ('triangle_count','boundary_mesh_edges','nonmanifold_mesh_edges','minimum_angle_p05_deg'):
                    case[variant+'_'+key] = stats[key]
                case[variant+'_same_count'] = stats['triangle_count']==previous[row.id].get(variant+'_triangle_count')
            cases.append(case)
    finally:
        gmsh.finalize()
    pairs = [c for c in cases if c['complete_pair']]
    report = dict(protocol_id='gmsh-single-pass-v10-20261219',cad_protocol_id=records[0]['protocol_id'],
                  cad_summary_sha256=sha256(HERE/'cad/summary.json'),models_attempted=len(cases),
                  complete_pairs=len(pairs),verified_native_meshes=sum(r['status']=='SUCCESS' for r in runs),
                  same_triangle_counts=sum(c['original_same_count'] and c['simplified_same_count'] for c in pairs),
                  same_mesh_arrays=sum(bool(c.get('original_same_arrays') and c.get('simplified_same_arrays')) for c in pairs),
                  reduced_triangles=sum(c['original_triangle_count']>c['simplified_triangle_count'] for c in pairs),
                  totals={v:sum(c[v+'_triangle_count'] for c in pairs) for v in ('original','simplified')},
                  incomplete=[c['id'] for c in cases if not c['complete_pair']], cases=cases)
    save('mesh_summary.json',report)
    df.merge(pd.DataFrame(cases),on=['id','name'],validate='one_to_one').to_csv(
        HERE/'per_model.csv', index=False, encoding='utf-8-sig')
    print({k:v for k,v in report.items() if k!='cases'})


if __name__ == '__main__':
    table, cad = verify_cad()
    if '--cad-only' not in sys.argv:
        verify_mesh(table,cad)
