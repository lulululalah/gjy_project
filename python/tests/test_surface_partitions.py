"""Exercise real native skin reconstruction and protected geometry."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFeat import BRepFeat_SplitShape
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from cad.rivets import face_signature, mapped
from cad.surface_partitions import closed_volume, remove_partitions


def split_box(offset=0):
    box = BRepPrimAPI_MakeBox(gp_Pnt(offset, 0, 0), 10, 10, 10).Shape()
    faces = mapped(box)
    host = next(topods.Face(faces.FindKey(i)) for i in range(1, faces.Size()+1)
                if abs(face_signature(faces.FindKey(i))['center'][2]-10) < 1e-6)
    splitter = BRepFeat_SplitShape(box)
    for x, y in [(2, 2), (6, 6)]:
        polygon = BRepBuilderAPI_MakePolygon()
        for dx, dy in [(0,0), (2,0), (2,2), (0,2)]:
            polygon.Add(gp_Pnt(offset+x+dx, y+dy, 10))
        polygon.Close()
        splitter.Add(polygon.Wire(), host)
    splitter.Build()
    if not splitter.IsDone():
        raise RuntimeError('Test skin partition construction failed')
    return splitter.Shape()


class SurfacePartitionTests(unittest.TestCase):
    def test_partial_edit_retains_an_isolated_predicted_shell(self):
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        shape = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(shape)
        builder.Add(shape, split_box())
        polygon = BRepBuilderAPI_MakePolygon()
        for xyz in [(20, 0, 0), (23, 0, 0), (20, 3, 2)]:
            polygon.Add(gp_Pnt(*xyz))
        polygon.Close()
        protected = BRepBuilderAPI_MakeFace(polygon.Wire()).Face()
        builder.Add(shape, protected)
        faces = mapped(shape)
        shell_id = faces.FindIndex(protected)
        seeds = [i for i in range(1, faces.Size()+1)
                 if abs(face_signature(faces.FindKey(i))['area']-4) < 1e-6]
        result, record = remove_partitions(shape, seeds+[shell_id], require_all=False)
        self.assertTrue(BRepCheck_Analyzer(result).IsValid())
        self.assertTrue(mapped(result).Contains(protected))
        self.assertEqual(record['retained_selected_face_ids'], [shell_id])
        self.assertEqual(record['faces_after'], 7)

    def test_same_support_islands_are_merged_without_changing_closed_volume(self):
        shape = split_box()
        faces = mapped(shape)
        seeds = [i for i in range(1, faces.Size()+1)
                 if abs(face_signature(faces.FindKey(i))['area']-4) < 1e-6]
        result, record = remove_partitions(shape, seeds[:1])
        self.assertTrue(BRepCheck_Analyzer(result).IsValid())
        self.assertEqual(mapped(result).Size(), 6)
        self.assertEqual(len(record['additional_coincident_partitions']), 1)
        self.assertFalse(record['recognition_labels_modified'])
        self.assertAlmostEqual(closed_volume(shape), closed_volume(result), places=6)

    def test_other_partitioned_component_retains_native_faces(self):
        first, second = split_box(), split_box(30)
        compound = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(compound)
        builder.Add(compound, first)
        builder.Add(compound, second)
        faces = mapped(compound)
        seeds = [i for i in range(1, faces.Size()+1)
                 if face_signature(faces.FindKey(i))['center'][0] < 10
                 and abs(face_signature(faces.FindKey(i))['area']-4) < 1e-6]
        result, _ = remove_partitions(compound, seeds)
        output_faces, protected = mapped(result), mapped(second)
        self.assertEqual(output_faces.Size(), 14)
        self.assertTrue(all(output_faces.Contains(protected.FindKey(i))
                            for i in range(1, protected.Size()+1)))

    def test_noncoincident_protrusion_is_not_flattened(self):
        box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
        boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5,5,9), gp_Dir(0,0,1)), 1, 3).Shape()
        shape = BRepAlgoAPI_Fuse(box, boss).Shape()
        faces = mapped(shape)
        cap = next(i for i in range(1, faces.Size()+1)
                   if abs(face_signature(faces.FindKey(i))['center'][2]-12) < 1e-6)
        with self.assertRaisesRegex(ValueError, 'not all removable'):
            remove_partitions(shape, [cap])

    def test_curved_spline_skin_keeps_valid_pcurve_bindings(self):
        import math
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepBuilderAPI import (BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_NurbsConvert)
        from OCC.Core.BRepLib import breplib
        from OCC.Core.Geom import Geom_CylindricalSurface
        from OCC.Core.Geom2d import Geom2d_Ellipse
        from OCC.Core.gp import gp_Ax3, gp_Ax2d, gp_Pnt2d, gp_Dir2d
        surface = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0,0,0), gp_Dir(0,0,1)), 10.)
        face = BRepBuilderAPI_MakeFace(surface, .2, 2.8, -5., 5., 1e-7).Face()
        curve = Geom2d_Ellipse(gp_Ax2d(gp_Pnt2d(1.5,0), gp_Dir2d(0,1)), 1.5, .3)
        edge = BRepBuilderAPI_MakeEdge(curve, surface, 0., 2*math.pi).Edge()
        self.assertTrue(breplib.BuildCurve3d(edge, 1e-7))
        splitter = BRepFeat_SplitShape(face)
        splitter.Add(BRepBuilderAPI_MakeWire(edge).Wire(), face)
        splitter.Build()
        shape = BRepBuilderAPI_NurbsConvert(splitter.Shape(), True).Shape()
        faces = mapped(shape)
        seed = min(range(1, faces.Size()+1), key=lambda i: face_signature(faces.FindKey(i))['area'])
        result, _ = remove_partitions(shape, [seed])
        self.assertEqual(mapped(result).Size(), 1)
        self.assertTrue(BRepCheck_Analyzer(result).IsValid())


if __name__ == '__main__':
    unittest.main()
