"""Native-file checks and paired summaries for the frozen single-pass CAD-v10 follow-up."""
from pathlib import Path
import argparse, hashlib, json, math, re, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
MESH = WORK
sys.path.insert(0, str(ROOT / 'python'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def signed_rank(differences):
    """Exact conditional sign enumeration, with midranks and zero omission."""
    x = np.asarray(differences, dtype=float)
    assert np.isfinite(x).all()
    x = x[x != 0]
    if not len(x):
        return dict(n_nonzero=0, positive_rank_sum=0., p_two_sided=1.)
    order = np.argsort(np.abs(x), kind='stable')
    ranks2 = np.empty(len(x), dtype=int)
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and abs(x[order[end]]) == abs(x[order[start]]):
            end += 1
        ranks2[order[start:end]] = start + end + 1
        start = end
    total = int(ranks2.sum())
    counts = [0] * (total + 1)
    counts[0] = 1
    reached = 0
    for rank in ranks2:
        for old in range(reached, -1, -1):
            counts[old + rank] += counts[old]
        reached += int(rank)
    observed = int(ranks2[x > 0].sum())
    smaller = min(observed, total - observed)
    probability = min(1., 2 * sum(counts[:smaller + 1]) / (2 ** len(x)))
    return dict(n_nonzero=len(x), positive_rank_sum=observed / 2, p_two_sided=probability)


def stats(values):
    x = np.asarray(values, dtype=float)
    assert len(x) and np.isfinite(x).all()
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                minimum=float(x.min()), maximum=float(x.max()),
                sample_sd=float(x.std(ddof=1)) if len(x) > 1 else None)


def paired(original, simplified, groups=None):
    a, b = np.asarray(original, dtype=float), np.asarray(simplified, dtype=float)
    assert (a > 0).all()
    result=dict(original=stats(a), simplified=stats(b),
                reduction_percent=stats(100 * (a - b) / a),
                paired_change=stats(b - a), signed_rank=signed_rank(b - a))
    if groups is not None:
        assert len(groups)==len(a)
        grouped={group:float(np.mean((b-a)[np.asarray(groups)==group])) for group in sorted(set(groups))}
        result.update(group_count=len(grouped),group_mean_differences=grouped,
                      group_signed_rank=signed_rank(list(grouped.values())))
    return result


def geometry_summary():
    folder = WORK / 'geometry'
    source = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    assert source['status'] == 'COMPLETED' and len(source['cases']) == 25
    protocol = json.loads((folder / 'protocol.json').read_text(encoding='utf-8'))
    assert protocol['protocol_id']=='native-cad-sampled-deviation-v10-20261219'
    assert source['protocol_sha256'] == sha(folder / 'protocol.json')
    assert protocol['cad_summary_sha256']==sha(ROOT/'results/single_pass_batch_20261219/cad/summary.json')
    assert protocol['worker_sha256']==sha(WORK/'geometry_check.py')
    assert protocol['code_sha256'] == sha(ROOT / 'python/geometry/surface_distance.py')
    cases = []
    for row in source['cases']:
        assert row['status'] == 'COMPLETED'
        spec = next(r for r in protocol['cases'] if r['id'] == row['id'])
        for variant in ['original', 'simplified']:
            assert sha(ROOT / spec[variant]['path']) == spec[variant]['sha256']
        if row.get('exact_step_data_identity'):
            def data(path):
                text = path.read_text(errors='strict')
                return re.search(r'\bDATA\s*;(.*?)ENDSEC\s*;', text, re.S | re.I).group(1)
            assert data(ROOT / spec['original']['path']) == data(ROOT / spec['simplified']['path'])
            cases.append(dict(id=row['id'], exact_step_data_identity=True, maximum_over_D=0.))
            continue
        item = dict(id=row['id'], exact_step_data_identity=False, directions={})
        maxima3, maxima5 = [], []
        for direction, info in row['directions'].items():
            self_check=info['self_distance_check']
            assert self_check['protocol_sha256']==sha(folder/'protocol.json')
            assert self_check['points']==info['grid5']['n']
            assert self_check['maximum']<=max(1e-8*row['original_diagonal'],1e-7)
            source_variant = direction.split('_to_')[0]
            cache = folder / row['id'] / (source_variant + '_samples.npz')
            assert sha(cache) == info['cache_sha256']
            with np.load(cache) as z:
                d, coarse, near, ids = z['distances'], z['coarse'], z['near'], z['face_ids']
                assert np.isfinite(d).all() and (d >= 0).all()
                assert len(d) == info['grid5']['n']
                assert len(np.unique(ids)) == info['sampled_faces']
                assert len(z['fallback']) == len(info['vertex_fallback_faces'])
                D = row['original_diagonal']
                for key, subset in [('grid3', coarse), ('grid5', np.ones(len(d), bool)),
                                    ('near_features_grid5', near), ('far_background_grid5', ~near)]:
                    expected = info[key]
                    if not subset.any():
                        assert expected is None
                        continue
                    assert math.isclose(float(d[subset].max() / D), expected['maximum_over_D'], rel_tol=1e-12, abs_tol=1e-15)
                    assert math.isclose(float(np.quantile(d[subset], .95) / D), expected['p95_over_D'], rel_tol=1e-12, abs_tol=1e-15)
            maxima3.append(info['grid3']['maximum_over_D'])
            maxima5.append(info['grid5']['maximum_over_D'])
            item['directions'][direction] = dict(
                samples=info['grid5']['n'], sampled_faces=info['sampled_faces'], total_faces=info['total_faces'],
                vertex_fallback_faces=len(info['vertex_fallback_faces']),
                self_check_maximum_over_D=self_check['maximum_over_D'],
                maximum_over_D=info['grid5']['maximum_over_D'], p95_over_D=info['grid5']['p95_over_D'],
                far_maximum_over_D=info['far_background_grid5']['maximum_over_D'] if info['far_background_grid5'] else None,
                near_maximum_over_D=info['near_features_grid5']['maximum_over_D'] if info['near_features_grid5'] else None)
        item.update(maximum_over_D=max(maxima5), coarse_maximum_over_D=max(maxima3),
                    maximum_grid_increment_over_D=max(maxima5) - max(maxima3))
        assert item['maximum_grid_increment_over_D'] >= -1e-15
        cases.append(item)
    sampled = [r for r in cases if not r['exact_step_data_identity']]
    far = [d['far_maximum_over_D'] for r in sampled for d in r['directions'].values() if d['far_maximum_over_D'] is not None]
    result = dict(status='COMPLETED', source_sha256=sha(folder / 'summary.json'), cases=cases,
        exact_identity_cases=[r['id'] for r in cases if r['exact_step_data_identity']],
        changed_pair_maximum_over_D=stats([r['maximum_over_D'] for r in sampled]),
        maximum_grid_increment_over_D=stats([r['maximum_grid_increment_over_D'] for r in sampled]),
        largest_far_background_sample_distance_over_D=max(far),
        total_sample_points=sum(d['samples'] for r in sampled for d in r['directions'].values()),
        total_face_occurrences=sum(d['total_faces'] for r in sampled for d in r['directions'].values()),
        sampled_face_occurrences=sum(d['sampled_faces'] for r in sampled for d in r['directions'].values()),
        fallback_face_directions=sum(d['vertex_fallback_faces'] for r in sampled for d in r['directions'].values()),
        unsampled_face_directions=sum(d['total_faces'] - d['sampled_faces'] for r in sampled for d in r['directions'].values()),
        self_checked_points=sum(d['samples'] for r in sampled for d in r['directions'].values()),
        maximum_self_distance_over_D=max(d['self_check_maximum_over_D'] for r in sampled for d in r['directions'].values()),
        interpretation='Per-face finite UV samples with native point-to-boundary distances. Quantiles are sample distributions, not area-weighted surface distributions. No certified continuous Hausdorff bound or physical fidelity acceptance threshold is implied.')
    save(WORK / 'geometry_aggregate.json', result)
    print('GEOMETRY_VERIFIED', len(cases), 'max/D', result['changed_pair_maximum_over_D']['maximum'])


def mesh_summary():
    protocol_path = MESH / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    status = json.loads((MESH / 'status.json').read_text(encoding='utf-8'))
    assert status['status'] == 'WORKERS_COMPLETED'
    executions = json.loads((MESH / 'execution_records.json').read_text(encoding='utf-8'))
    assert len(executions) == len(protocol['plan']) == 176
    manifest_path=ROOT/'data/manifest.json'
    group_by_id={str(r['dataset_id']):r['group_id'] for r in json.loads(manifest_path.read_text(encoding='utf-8'))['models']}
    assert protocol['protocol_id']=='cad-v10-single-pass-serial-20261219'
    assert protocol['worker_source_sha256']==sha(MESH/'source/gmsh_surface.py')
    assert protocol['cad_summary_sha256']==sha(ROOT/'results/single_pass_batch_20261219/cad/summary.json')
    assert protocol['original_summary_sha256']==sha(ROOT/'results/single_pass_batch_20261219/mesh_summary.json')
    last_finish = 0.
    records, failures, native = {}, [], []
    sys.path.insert(0, str(ROOT / 'work/gmsh_runtime_4_15_2'))
    import gmsh
    from geometry.gmsh_surface import extract_mesh, triangle_statistics
    gmsh.initialize(['follow-up-native-audit', '-nopopup'], readConfigFiles=False)
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        for execution, expected in zip(executions, protocol['plan']):
            assert execution['job'] == expected
            path = ROOT / execution['record']
            record = json.loads(path.read_text(encoding='utf-8'))
            assert last_finish <= record['started_unix'] < record['finished_unix']
            last_finish = record['finished_unix']
            assert record['worker_finished'] and record['job'] == expected
            assert record['protocol_sha256'] == sha(protocol_path)
            assert record['worker_source_sha256'] == protocol['worker_source_sha256']
            controls = MESH / 'controls' / expected['id'] / (expected['level'] + '.json')
            assert record['controls_sha256'] == sha(controls)
            case = next(r for r in protocol['cases'] if r['id'] == expected['id'])
            assert record['step_sha256'] == sha(ROOT / case[expected['variant'] + '_step'])
            key = (expected['id'], expected['level'], expected['repeat'], expected['variant'])
            assert key not in records
            records[key] = record
            if record['status'] != 'SUCCESS':
                failures.append(dict(job=expected, status=record['status'], error=record.get('error', '')))
                continue
            assert record['gmsh_version']=='4.15.2'
            assert Path(record['step']) == ROOT / case[expected['variant'] + '_step']
            assert record['last_mesh_seconds'] == record['runs'][0]['mesh_seconds']
            assert record['worker_returncode'] == 0 and len(record['runs']) == 1
            assert record['controls'] == json.loads(controls.read_text(encoding='utf-8'))
            run = record['runs'][0]
            assert run['mesh_seconds'] > 0 and run['degenerate_triangle_count'] == 0
            if expected['repeat'] == 1:
                gmsh.clear(); gmsh.open(str(path.with_suffix('.msh')))
                points, triangles, _ = extract_mesh(gmsh)
                with np.load(path.with_suffix('.npz')) as z:
                    np.testing.assert_array_equal(triangles, z['triangles'])
                    np.testing.assert_array_equal(points, z['points'])
                calculated = triangle_statistics(points, triangles)
                for name, value in calculated.items():
                    if value is None or isinstance(value, str):
                        assert run[name] == value, (key, name)
                    else:
                        assert math.isclose(value, run[name], rel_tol=1e-12, abs_tol=1e-12), (key, name)
                native.append(dict(job=expected, msh_sha256=sha(path.with_suffix('.msh')),
                                   npz_sha256=sha(path.with_suffix('.npz'))))
    finally:
        gmsh.finalize()
    per_case, levels = [], {}
    for level, repeats in [('medium', 3), ('fine', 1)]:
        rows = []
        for case in protocol['cases']:
            pair = {v: [records[(case['id'], level, repeat, v)] for repeat in range(1, repeats + 1)] for v in ['original', 'simplified']}
            if any(r['status'] != 'SUCCESS' for rr in pair.values() for r in rr):
                continue
            row = dict(id=case['id'], level=level,group=group_by_id[case['id']])
            for v, rr in pair.items():
                run = rr[0]['runs'][0]
                row[v] = dict(cad_faces=case[v + '_cad_faces'],
                    triangle_count=run['triangle_count'], nodes=run['referenced_node_count'],
                    angle_p05=run['minimum_angle_p05_deg'],
                    nonmanifold_mesh_edges=run['nonmanifold_mesh_edges'],
                    boundary_mesh_edges=run['boundary_mesh_edges'],
                    invalid_element_warning=any('elements remain invalid' in message.lower()
                        for message in rr[0].get('gmsh_messages', [])),
                    mesh_times=[r['runs'][0]['mesh_seconds'] for r in rr],
                    median_mesh_seconds=float(np.median([r['runs'][0]['mesh_seconds'] for r in rr])),
                    repeated_triangle_counts=[r['runs'][0]['triangle_count'] for r in rr])
            rows.append(row)
        assert rows, f'No complete {level} pairs'
        values = {}
        for field in ['cad_faces', 'triangle_count', 'nodes', 'angle_p05', 'median_mesh_seconds']:
            values[field] = paired([r['original'][field] for r in rows], [r['simplified'][field] for r in rows],[r['group'] for r in rows])
        levels[level] = dict(complete_pairs=len(rows),airframe_groups=len(set(r['group'] for r in rows)),complete_ids=[r['id'] for r in rows], quantities=values)
        per_case.extend(rows)
    previous = {r['id']: r for r in json.loads((ROOT / 'results/single_pass_batch_20261219/mesh_summary.json').read_text(encoding='utf-8'))['cases']}
    figure_comparison = []
    for row in per_case:
        if row['level'] != 'medium':
            continue
        for variant in ['original', 'simplified']:
            old_record_path = ROOT / previous[row['id']][variant + '_record']
            fresh = MESH / 'meshes' / row['id'] / 'medium' / ('r1_' + variant + '.npz')
            with np.load(fresh) as a, np.load(old_record_path.with_suffix('.npz')) as b:
                identical = all(np.array_equal(a[k], b[k]) for k in ['points', 'triangles'])
            figure_comparison.append(dict(id=row['id'], variant=variant, arrays_identical=identical))
    common_ids = sorted(set(levels['medium']['complete_ids']) & set(levels['fine']['complete_ids']))
    sensitivity = {}
    for level in ['medium', 'fine']:
        rows = [r for r in per_case if r['level'] == level and r['id'] in common_ids]
        sensitivity[level] = {field: paired([r['original'][field] for r in rows], [r['simplified'][field] for r in rows],[r['group'] for r in rows])
                              for field in ['triangle_count', 'nodes', 'angle_p05']}
    result = dict(status='COMPLETED', protocol_sha256=sha(protocol_path), attempted_workers=len(records), failures=failures,
        native_files_verified=len(native), native=native, levels=levels, per_case=per_case,
        refinement_common_ids=common_ids, refinement_common_cohort=sensitivity,
        airframe_manifest_sha256=sha(manifest_path),
        frozen_figure_comparison=figure_comparison,
        analysis_policy='First fresh trial for discretisation and quality; all three fresh medium trials for per-endpoint median time. Descriptive means weight models equally. Primary signed-rank tests use mean raw endpoint changes within airframe groups, with exact sign enumeration, midranks, and exact zero omission. Model-level tests are retained as supplementary diagnostics. Fine timing has only one trial and is exploratory.',
        interpretation='The preselected 22 previously complete pairs. Original 25-model failures remain in the baseline report. Serial desktop workers do not establish isolated hardware timing or aerodynamic fidelity.')
    save(MESH / 'verified_summary.json', result)
    print('MESH_VERIFIED', 'attempts', len(records), 'failures', len(failures), 'native', len(native))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scope', choices=['geometry', 'mesh', 'all'])
    args = parser.parse_args()
    if args.scope in ['geometry', 'all']:
        geometry_summary()
    if args.scope in ['mesh', 'all']:
        mesh_summary()
