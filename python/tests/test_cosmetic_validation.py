"""Exercise STEP readback and preservation checks on real CAD geometry."""
import csv
from pathlib import Path
import shutil
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from cad.cosmetic_validation import validate_cosmetic_endpoint
from cad.rivets import export_step, face_signature, mapped
from cad.surface_partitions import remove_partitions
from geometry.measure import load_step
from test_surface_partitions import split_box
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt


class CosmeticValidationTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT/'work'/('cosmetic-test-'+uuid.uuid4().hex)
        self.folder.mkdir()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.assertTrue(self.folder.resolve().is_relative_to((ROOT/'work').resolve()))
        shutil.rmtree(self.folder)

    def fixture(self):
        builder = BRep_Builder()
        shape = TopoDS_Compound()
        builder.MakeCompound(shape)
        builder.Add(shape, split_box())
        polygon = BRepBuilderAPI_MakePolygon()
        for xyz in [(20, 0, 0), (23, 0, 0), (20, 3, 2)]:
            polygon.Add(gp_Pnt(*xyz))
        polygon.Close()
        builder.Add(shape, BRepBuilderAPI_MakeFace(polygon.Wire()).Face())
        source = self.folder/'source.step'
        export_step(shape, source)
        imported = load_step(source)
        faces = mapped(imported)
        selected = [i for i in range(1, faces.Size()+1)
                    if abs(face_signature(faces.FindKey(i))['area']-4) < 1e-6]
        csv_path = self.folder/'predictions.csv'
        with csv_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['face_id', 'pred_label'])
            writer.writerows((i, 2 if i in selected else 0) for i in range(1, faces.Size()+1))
        result, record = remove_partitions(imported, selected)
        return source, csv_path, result, record

    def test_valid_skin_merge_and_unrelated_shell_survive_step_readback(self):
        source, predictions, shape, record = self.fixture()
        target = self.folder/'target.step'
        export_step(shape, target)
        audit = validate_cosmetic_endpoint(source, target, predictions, record)
        self.assertTrue(audit['accepted'], audit)
        self.assertEqual(audit['free_edges_after'], audit['free_edges_before'])
        self.assertEqual(audit['missing_protected_face_ids'], [])

    def test_loss_of_an_unrelated_shell_is_rejected_even_without_volume_change(self):
        from OCC.Core.BRepTools import BRepTools_ReShape
        source, predictions, shape, record = self.fixture()
        faces = mapped(shape)
        protected = next(faces.FindKey(i) for i in range(1, faces.Size()+1)
                         if face_signature(faces.FindKey(i))['center'][0] > 15)
        remover = BRepTools_ReShape()
        remover.Remove(protected)
        target = self.folder/'bad.step'
        export_step(remover.Apply(shape), target)
        audit = validate_cosmetic_endpoint(source, target, predictions, record)
        self.assertFalse(audit['accepted'])
        self.assertTrue(audit['missing_protected_face_ids'])
        self.assertLess(audit['relative_closed_volume_change'], 1e-8)


if __name__ == '__main__':
    unittest.main()
