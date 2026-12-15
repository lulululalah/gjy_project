from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry.surface_distance import NativeSurfaceIndex
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox,BRepPrimAPI_MakeCylinder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_SHELL
from OCC.Core.TopoDS import TopoDS_Shape,topods
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface


class NativeDistanceTests(unittest.TestCase):
    def test_periodic_trimmed_torus_self_distance(self):
        # One analytic torus face reproduces a native face-extrema miss for
        # points inside a negative periodic parameter interval.
        self.assert_sampled_self_distance('periodic_torus_face.brep')

    def test_narrow_bspline_self_distance(self):
        self.assert_sampled_self_distance('narrow_bspline_face.brep')

    def assert_sampled_self_distance(self,name):
        shape=TopoDS_Shape()
        fixture=Path(__file__).parent/'fixtures'/name
        self.assertTrue(breptools.Read(shape,str(fixture),BRep_Builder()))
        face=topods.Face(shape);support=BRepAdaptor_Surface(face)
        u0,u1,v0,v1=breptools.UVBounds(face);index=NativeSurfaceIndex(face,1e-6)
        for a in [.15,.325,.5,.675,.85]:
            for b in [.15,.325,.5,.675,.85]:
                point=support.Value(u0+(u1-u0)*a,v0+(v1-v0)*b)
                self.assertLess(index.distance(np.asarray(point.Coord())),1e-8)

    def test_box_analytic_surface_distances(self):
        surface=NativeSurfaceIndex(BRepPrimAPI_MakeBox(1.,1.,1.).Shape(),1e-9)
        for point,expected in [([.5,.5,.5],.5),([2,.5,.5],1.),([2,2,.5],np.sqrt(2)),([1,.2,.2],0.)]:
            self.assertAlmostEqual(surface.distance(point),expected,places=9)

    def test_cylinder_side_and_cap(self):
        surface=NativeSurfaceIndex(BRepPrimAPI_MakeCylinder(1.,2.).Shape(),1e-9)
        self.assertAlmostEqual(surface.distance([2,0,1]),1.,places=9)
        self.assertAlmostEqual(surface.distance([0,0,3]),1.,places=9)

    def test_pruning_matches_full_native_shape(self):
        shape=BRepPrimAPI_MakeCylinder(1.,2.).Shape();surface=NativeSurfaceIndex(shape,1e-9)
        # A solid query reports zero for interior points. Compare its boundary
        # shell to verify a surface distance instead of volume containment.
        shells=TopExp_Explorer(shape,TopAbs_SHELL);self.assertTrue(shells.More());boundary=shells.Current()
        for point in np.random.default_rng(17).uniform(-3,3,(15,3)):
            vertex=BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float,point))).Vertex()
            full=BRepExtrema_DistShapeShape(vertex,boundary);full.Perform();self.assertTrue(full.IsDone())
            self.assertAlmostEqual(surface.distance(point),full.Value(),places=8)

if __name__=='__main__':unittest.main()
