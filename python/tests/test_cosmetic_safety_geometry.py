"""CLI regression: mixed predictions must not erase an isolated open component."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from cad.rivets import export_step, face_signature, mapped
from cad.rivet_validation import correspondence, free_edges
from cad.cosmetic_validation import validate_cosmetic_endpoint, protected_support
from geometry.measure import load_step
from test_surface_partitions import split_box
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.TopAbs import TopAbs_WIRE
from OCC.Core.gp import gp_Pnt


AULIRA_CASE = ROOT/'results/cosmetic_safety_fix_20261214/cad/AULIRA_2'


class CosmeticSafetyGeometryTests(unittest.TestCase):
    @unittest.skipUnless((AULIRA_CASE/'AULIRA_2_rivet_removed.step').is_file() and
                         (AULIRA_CASE/'surface_candidates.csv').is_file(),
                         'Requires the recorded AULIRA Stage-I endpoint and predictions')
    def test_aulira_keeps_the_nacelle_closed_and_preserves_unselected_geometry(self):
        detector = Path(os.environ.get('COSMETIC_REMOVAL_DETECTOR', ROOT/'build/Release/Detector.exe'))
        source = AULIRA_CASE/'AULIRA_2_rivet_removed.step'
        predictions = AULIRA_CASE/'surface_candidates.csv'
        folder = ROOT/'work'/('cosmetic-aulira-test-'+uuid.uuid4().hex)
        folder.mkdir()
        try:
            target = folder/'output.step'
            env = os.environ.copy()
            env['PATH'] = str(detector.parent)+os.pathsep+os.environ.get('SYSTEMROOT', 'C:/Windows')+'/System32'
            result = subprocess.run([str(detector), '--rebuild-embedded-window-hosts', str(source),
                str(predictions), str(target), 'aulira'], env=env, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            audit = validate_cosmetic_endpoint(source, target, predictions)
            self.assertTrue(audit['accepted'], audit)
            self.assertEqual(audit['free_edges_before'], 0)
            self.assertEqual(audit['free_edges_after'], 0)
            self.assertEqual(audit['missing_protected_face_ids'], [])
            original, output = load_step(source), load_step(target)
            original_faces, output_faces = mapped(original), mapped(output)
            self.assertIn(23, audit['edited_host_face_ids'])
            for fid in audit['edited_host_face_ids']:
                host = original_faces.FindKey(fid)
                before_loops = mapped(host, TopAbs_WIRE).Size()
                matches = [output_faces.FindKey(i) for i in range(1, output_faces.Size()+1)
                           if protected_support(host, output_faces.FindKey(i), audit['support_tolerance'])[0]]
                self.assertTrue(matches)
                after_loops = min(mapped(face, TopAbs_WIRE).Size() for face in matches)
                self.assertGreater(before_loops, 1)
                self.assertEqual(after_loops, 1, 'Window bores must be filled on the retained host skin')
        finally:
            self.assertTrue(folder.resolve().is_relative_to((ROOT/'work').resolve()))
            shutil.rmtree(folder)

    def test_native_partial_edit_retains_a_predicted_isolated_component(self):
        detector = Path(os.environ.get('COSMETIC_REMOVAL_DETECTOR', ROOT/'build/Release/Detector.exe'))
        folder = ROOT/'work'/('cosmetic-native-test-'+uuid.uuid4().hex)
        folder.mkdir()
        try:
            shape = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(shape)
            builder.Add(shape, split_box())
            polygon = BRepBuilderAPI_MakePolygon()
            for xyz in [(20, 0, 0), (23, 0, 0), (20, 3, 2)]:
                polygon.Add(gp_Pnt(*xyz))
            polygon.Close()
            builder.Add(shape, BRepBuilderAPI_MakeFace(polygon.Wire()).Face())
            source, target = folder/'input.step', folder/'output.step'
            export_step(shape, source)
            original = load_step(source)
            faces = mapped(original)
            values = {i: face_signature(faces.FindKey(i)) for i in range(1, faces.Size()+1)}
            shell_id = next(i for i, item in values.items() if item['center'][0] > 15)
            selected = {i for i, item in values.items() if abs(item['area']-4) < 1e-6} | {shell_id}
            predictions = folder/'pred.csv'
            with predictions.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['face_id', 'pred_label'])
                writer.writerows((i, 2 if i in selected else 0) for i in values)
            env = os.environ.copy()
            env['PATH'] = str(detector.parent)+os.pathsep+os.environ.get('SYSTEMROOT', 'C:/Windows')+'/System32'
            result = subprocess.run([str(detector), '--remove-predicted-surface-features',
                str(source), str(predictions), str(target)], env=env, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            output = load_step(target)
            actual = mapped(output)
            self.assertTrue(BRepCheck_Analyzer(output).IsValid())
            self.assertLess(actual.Size(), faces.Size())
            matches = correspondence({shell_id:values[shell_id]},
                {i:face_signature(actual.FindKey(i)) for i in range(1, actual.Size()+1)}, 30)
            self.assertIn(shell_id, matches)
            self.assertEqual(free_edges(original, faces), free_edges(output, actual))
        finally:
            self.assertTrue(folder.resolve().is_relative_to((ROOT/'work').resolve()))
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
