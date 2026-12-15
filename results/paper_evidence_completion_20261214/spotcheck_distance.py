"""Cross-check accelerated queries against full native boundary compounds."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'python'))
from geometry.measure import load_step
from cad.rivets import mapped
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((WORK / 'geometry/protocol.json').read_text())
    generator = np.random.default_rng(20261214)
    checks = []
    for case_id, source in [('014','original'),('014','simplified'),('075','original'),('075','simplified'),('069','original')]:
        case = next(r for r in protocol['cases'] if r['id'] == case_id)
        target = 'simplified' if source == 'original' else 'original'
        cache = WORK / 'geometry' / case_id / (source + '_samples.npz')
        cache_hash = sha(cache)
        with np.load(cache) as z:
            points, distances = z['points'], z['distances']
        assert np.isfinite(distances).all(), 'Select completed cache directions only.'
        selected = sorted(set([int(np.argmax(distances)), *generator.choice(len(points), 4, replace=False).tolist()]))
        path = ROOT / case[target]['path']
        assert sha(path) == case[target]['sha256']
        shape = load_step(path); faces = mapped(shape)
        builder = BRep_Builder(); boundary = TopoDS_Compound(); builder.MakeCompound(boundary)
        for index in range(1, faces.Size()+1):
            builder.Add(boundary, faces.FindKey(index))
        result_path = WORK / 'geometry' / case_id / 'result.json'
        D = json.loads(result_path.read_text())['original_diagonal']
        for index in selected:
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, points[index]))).Vertex()
            query = BRepExtrema_DistShapeShape(vertex, boundary); query.Perform()
            assert query.IsDone()
            full = float(query.Value()); error = abs(full - float(distances[index]))
            # The full face-extrema query is a known imperfect upper-bound
            # candidate on periodic/narrow surfaces, rather than a zero oracle.
            assert float(distances[index]) <= full+max(1e-9,1e-10*D), (case_id,source,index,distances[index],full)
            checks.append(dict(id=case_id, source=source, sample_index=index,
                cached_distance=float(distances[index]), full_boundary_distance=full,
                error_over_D=error/D, agrees_with_full_query=error<=max(1e-9,1e-10*D),cache_sha256=cache_hash))
        assert sha(cache) == cache_hash
        print('NATIVE_BOUNDARY_SPOTCHECK', case_id, source, len(selected), flush=True)
    (WORK / 'geometry_index_spotcheck.json').write_text(json.dumps(dict(status='PASSED', checks=checks,
        interpretation='Deterministic checks at selected native sample points, including each cache maximum. Refined distances must not exceed the full-boundary extrema candidate. Native extrema are not used as an exact oracle after the documented periodic/narrow-surface misses. Self-distance oracles and sample coverage are checked separately; no continuous bound is certified.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
