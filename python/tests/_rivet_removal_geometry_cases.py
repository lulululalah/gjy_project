"""Fixtures intentionally exercise exported geometry, not deletion counters."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import shutil
import unittest
import uuid
from contextlib import contextmanager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from cad import rivets as g
from cad.surface_partitions import closed_volume
from cad.rivet_validation import validate_rivet_endpoint
from geometry.measure import load_step
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepCheck import BRepCheck_Analyzer, BRepCheck_Shell, BRepCheck_NoError
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.TopAbs import TopAbs_SOLID, TopAbs_SHELL
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec


@contextmanager
def fixture_directory():
    root=(ROOT/'work').resolve()
    folder=root/('rivet-removal-'+uuid.uuid4().hex)
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        if not folder.resolve().is_relative_to(root):
            raise RuntimeError('Fixture cleanup escaped the workspace')
        shutil.rmtree(folder)


class RivetRemovalGeometryCases(unittest.TestCase):
    def placements(self):
        return [dict(point=[x,2.,1.], normal=[0.,0.,1.], radius=.1, height=.065,
                     embed_depth=.035, footprint=footprint, solid_id=1, instance_id=i)
                for i,(x,footprint) in enumerate([(2.,'round'),(6.,'hexagon')],1)]

    def remove(self, shape, rivet_faces, incomplete=False, removed_solids=0, retained_predictions=0):
        detector=Path(os.environ.get('RIVET_REMOVAL_DETECTOR', ROOT/'build/Release/Detector.exe')).resolve()
        self.assertTrue(detector.is_file(), 'Build Detector or set RIVET_REMOVAL_DETECTOR')
        # Keep fixtures and their recursive cleanup within the workspace.
        with fixture_directory() as temporary:
            folder=Path(temporary);source=folder/'input.step';target=folder/'removed.step'
            g.export_step(shape,source)
            imported=load_step(source);faces=g.mapped(imported)
            signatures={i:g.face_signature(face) for i,(face,_) in enumerate(rivet_faces)}
            selected,_=g.match_signatures(signatures,imported,100.)
            self.assertEqual(len(selected),len(rivet_faces))
            predictions=folder/'predictions.csv'
            with predictions.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['face_id','pred_label'])
                for i in range(1,faces.Size()+1-int(incomplete)):
                    writer.writerow([i,int(i in selected.values())])
            env=os.environ.copy()
            env['PATH']=str(detector.parent)+os.pathsep+os.environ.get('SystemRoot','C:/Windows')+'/System32'
            result=subprocess.run([str(detector),'--remove-predicted-rivets',str(source),str(predictions),str(target)],
                env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
            if incomplete:
                self.assertNotEqual(result.returncode,0,result.stdout)
                self.assertFalse(target.exists())
                self.assertIn('mismatched data',result.stdout)
                return None
            self.assertEqual(result.returncode,0,result.stdout)
            validation=validate_rivet_endpoint(source,target,predictions)
            self.assertTrue(validation['accepted'],validation)
            self.assertEqual(len(validation['remaining_selected_face_ids']),retained_predictions)
            output=load_step(target)
            self.assertTrue(BRepCheck_Analyzer(output).IsValid())
            self.assertEqual(g.mapped(output,TopAbs_SOLID).Size(),g.mapped(imported,TopAbs_SOLID).Size()-removed_solids)
            shells=g.mapped(output,TopAbs_SHELL)
            for i in range(1,shells.Size()+1):
                self.assertEqual(BRepCheck_Shell(topods.Shell(shells.FindKey(i))).Closed(),BRepCheck_NoError)
            output_faces=g.mapped(output)
            surviving=set()
            for i in range(1,output_faces.Size()+1):
                value=g.face_signature(output_faces.FindKey(i))
                for key,signature in signatures.items():
                    same=(np.isclose(value['area'],signature['area'],rtol=2e-5,atol=1e-7)
                        and np.linalg.norm(np.asarray(value['center'])-signature['center'])<2e-5)
                    if same:surviving.add(key)
            self.assertEqual(len(surviving),retained_predictions)
            self.assertIn(f'Remaining selected rivet faces: {retained_predictions}',result.stdout)
            return output

    def test_round_and_hexagonal_rivets_restore_closed_host(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        injected,faces=g.fuse_wing(host,self.placements())
        result=self.remove(injected,faces)
        self.assertEqual(g.mapped(result).Size(),6)
        self.assertAlmostEqual(closed_volume(result),closed_volume(host),places=6)

    def test_unselected_rivet_and_unrelated_component_survive(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        injected,faces=g.fuse_wing(host,self.placements())
        other=BRepAlgoAPI_Fuse(BRepPrimAPI_MakeBox(gp_Pnt(20.,0.,0.),2.,3.,4.).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(22.,0.,0.),2.,3.,4.).Shape()).Shape()
        builder=BRep_Builder();compound=TopoDS_Compound();builder.MakeCompound(compound)
        builder.Add(compound,injected);builder.Add(compound,other)
        selected=[item for item in faces if item[1]['instance_id']==1]
        result=self.remove(compound,selected)
        protected=g.mapped(other)
        signatures={i:g.face_signature(protected.FindKey(i)) for i in range(1,protected.Size()+1)}
        unselected=[item for item in faces if item[1]['instance_id']==2]
        signatures.update({100+i:g.face_signature(face) for i,(face,_) in enumerate(unselected)})
        kept,_=g.match_signatures(signatures,result,100.)
        self.assertEqual(len(kept),len(signatures))
        expected,_=g.fuse_wing(host,self.placements()[1:])
        self.assertAlmostEqual(closed_volume(result),closed_volume(expected)+closed_volume(other),places=6)

    def test_translated_spline_host_survives_step_roundtrip(self):
        transform=gp_Trsf();transform.SetTranslation(gp_Vec(30.,-12.,7.))
        host=BRepPrimAPI_MakeCylinder(10.,8.).Shape().Moved(TopLoc_Location(transform))
        angle=1.;normal=[math.cos(angle),math.sin(angle),0.]
        placement=dict(point=[30.+10.*normal[0],-12.+10.*normal[1],11.],normal=normal,
            radius=.15,height=.065,embed_depth=.035,footprint='round',solid_id=1,instance_id=1)
        injected,faces=g.fuse_wing(host,[placement])
        converter=BRepBuilderAPI_NurbsConvert(injected,True)
        converted_faces=[(converter.ModifiedShape(face),placement) for face,placement in faces]
        result=self.remove(converter.Shape(),converted_faces)
        self.assertEqual(g.mapped(result).Size(),g.mapped(host).Size())
        # STEP/NURBS quadrature introduces a small integration difference.
        self.assertLess(abs(closed_volume(result)-closed_volume(host))/closed_volume(host),1e-6)

    def test_incomplete_prediction_csv_is_rejected(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        injected,faces=g.fuse_wing(host,self.placements())
        self.remove(injected,faces,incomplete=True)

    def test_fully_selected_small_solid_can_be_removed(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        head=BRepPrimAPI_MakeCylinder(.1,.065).Shape()
        transform=gp_Trsf();transform.SetTranslation(gp_Vec(2.,2.,1.1))
        head=head.Moved(TopLoc_Location(transform))
        builder=BRep_Builder();compound=TopoDS_Compound();builder.MakeCompound(compound)
        builder.Add(compound,host);builder.Add(compound,head)
        faces=g.mapped(head)
        result=self.remove(compound,[(faces.FindKey(i),{}) for i in range(1,faces.Size()+1)],removed_solids=1)
        self.assertEqual(g.mapped(result).Size(),6)
        self.assertAlmostEqual(closed_volume(result),closed_volume(host),places=6)

    def test_partial_prediction_does_not_expand_onto_background_faces(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        injected,faces=g.fuse_wing(host,self.placements())
        first=[item for item in faces if item[1]['instance_id']==1]
        second=[item for item in faces if item[1]['instance_id']==2]
        cap=max(second,key=lambda item:g.face_signature(item[0])['center'][2])
        result=self.remove(injected,first+[cap],retained_predictions=1)
        protected={i:g.face_signature(face) for i,(face,_) in enumerate(second)}
        kept,_=g.match_signatures(protected,result,100.)
        self.assertEqual(len(kept),len(second))
        expected,_=g.fuse_wing(host,self.placements()[1:])
        self.assertAlmostEqual(closed_volume(result),closed_volume(expected),places=6)

    def test_validator_rejects_loss_of_an_unrelated_component(self):
        host=BRepPrimAPI_MakeBox(10.,4.,1.).Shape()
        injected,rivets=g.fuse_wing(host,self.placements())
        other=BRepPrimAPI_MakeBox(gp_Pnt(20.,0.,0.),2.,3.,4.).Shape()
        builder=BRep_Builder();compound=TopoDS_Compound();builder.MakeCompound(compound)
        builder.Add(compound,injected);builder.Add(compound,other)
        with fixture_directory() as folder:
            source,target,predictions=folder/'input.step',folder/'bad.step',folder/'predictions.csv'
            g.export_step(compound,source);g.export_step(host,target)
            imported=load_step(source);faces=g.mapped(imported)
            selected,_=g.match_signatures({i:g.face_signature(face) for i,(face,_) in enumerate(rivets)},imported,100.)
            with predictions.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['face_id','pred_label'])
                writer.writerows((i,int(i in selected.values())) for i in range(1,faces.Size()+1))
            validation=validate_rivet_endpoint(source,target,predictions)
            self.assertFalse(validation['accepted'])
            self.assertEqual(len(validation['missing_protected_face_ids']),6)


if __name__=='__main__':
    unittest.main()
