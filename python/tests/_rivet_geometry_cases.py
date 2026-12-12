from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cad import rivets as g
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Shell
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop


class RivetGeometryCases(unittest.TestCase):
    def placements(self):
        return [dict(point=[2.,2.,1.],normal=[0.,0.,1.],radius=.1,height=.065,embed_depth=.035,footprint='round',solid_id=1,instance_id=1),
                dict(point=[4.,2.,1.],normal=[0.,0.,1.],radius=.1,height=.065,embed_depth=.035,footprint='hexagon',solid_id=1,instance_id=2)]

    def test_round_and_hexagonal_heads_are_attached_and_all_exposed_faces_are_labeled(self):
        box=BRepPrimAPI_MakeBox(10.,4.,1.).Shape();result,faces=g.fuse_wing(box,self.placements())
        self.assertEqual(g.mapped(result,g.TopAbs_SOLID).Size(),1)
        self.assertEqual(len(faces),9)
        before,after=GProp_GProps(),GProp_GProps();brepgprop.VolumeProperties(box,before);brepgprop.VolumeProperties(result,after)
        self.assertGreater(after.Mass(),before.Mass())
        self.assertLess(after.Mass()-before.Mass(),.01)

    def test_other_components_and_existing_face_signatures_are_preserved(self):
        first=BRepPrimAPI_MakeBox(10.,4.,1.).Shape();second=BRepPrimAPI_MakeBox(gp_Pnt(20.,0.,0.),2.,3.,4.).Shape()
        shape=TopoDS_Compound();builder=BRep_Builder();builder.MakeCompound(shape);builder.Add(shape,first);builder.Add(shape,second)
        old=g.mapped(second);signatures={i:g.face_signature(old.FindKey(i)) for i in range(1,old.Size()+1)}
        result,_=g.inject(shape,self.placements());mapping,_=g.match_signatures(signatures,result,30.)
        self.assertEqual(len(mapping),6);self.assertEqual(g.mapped(result,g.TopAbs_SOLID).Size(),2)

    def test_open_skin_rejects_independent_fasteners(self):
        box=BRepPrimAPI_MakeBox(10.,4.,1.).Shape();faces=g.mapped(box)
        top=max((faces.FindKey(i) for i in range(1,faces.Size()+1)),key=lambda f:g.face_signature(f)['center'][2])
        shell=TopoDS_Shell();builder=BRep_Builder();builder.MakeShell(shell);builder.Add(shell,top)
        placements=[p|dict(solid_id=-1) for p in self.placements()]
        with self.assertRaisesRegex(ValueError,'closed-solid host'):g.inject(shell,placements)

    def test_open_main_wing_falls_back_to_closed_tail_exterior(self):
        frame=np.eye(3);main=BRepPrimAPI_MakeBox(gp_Pnt(0.,-50.,0.),20.,100.,1.).Shape()
        faces=g.mapped(main);top=max((faces.FindKey(i) for i in range(1,faces.Size()+1)),key=lambda f:g.face_signature(f)['center'][2])
        builder=BRep_Builder();shell=TopoDS_Shell();builder.MakeShell(shell);builder.Add(shell,top)
        tail=BRepPrimAPI_MakeBox(gp_Pnt(80.,-15.,0.),10.,30.,1.).Shape()
        shape=TopoDS_Compound();builder.MakeCompound(shape);builder.Add(shape,shell);builder.Add(shape,tail)
        hosts,box,_=g.choose_wings(shape,set(),frame)
        self.assertTrue(all(h['solid_id']==1 for h in hosts))
        self.assertTrue(all(h['box'][0][0]>70 for h in hosts))
        used=[];placements=[]
        for host in hosts:placements+=g.placements_for_wing(shape,host,frame,box,used)
        result,_=g.inject(shape,placements)
        self.assertEqual(len(placements),16);self.assertEqual(g.mapped(result,g.TopAbs_SOLID).Size(),1)
        mapping,_=g.match_signatures({'open_skin':g.face_signature(top)},result,100.)
        self.assertIn('open_skin',mapping)


if __name__=='__main__':unittest.main()
