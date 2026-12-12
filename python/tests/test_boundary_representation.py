from pathlib import Path
import os
import subprocess
import sys
from contextlib import contextmanager
import shutil
import uuid
import unittest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition.graph import infer_feature_columns,build_feature_frame,build_graph
from recognition.model import create_model

@contextmanager
def native_directory(parent):
    path=parent/('native_'+uuid.uuid4().hex)
    path.mkdir()
    try:yield path
    finally:
        if path.resolve().parent!=parent.resolve() or path.is_symlink():raise ValueError('Invalid fixture directory')
        shutil.rmtree(path)

def fixture():
    rows=[]
    for fid,area,perimeter,edges in [(1,40.,24.,1),(2,1000.,200.,5)]:
        rows.append(dict(id=fid,graph_id=0,model_name='same_geometry.step',label=2 if fid==1 else 0,
            area=area,perimeter=perimeter,relativeArea=area/1040,compactness=perimeter**2/(4*np.pi*area),surfaceType=1,
            centerX=float(fid),centerY=0.,centerZ=0.,normalizationCenterX=0.,normalizationCenterY=0.,normalizationCenterZ=0.,normalizationScale=.01,
            meanCurvature=.05,radius=10.,numWires=1 if fid==1 else 2,innerWireCount=0 if fid==1 else 1,
            minInnerWireLength=0. if fid==1 else 24.,maxInnerWireLength=0. if fid==1 else 24.,numEdges=edges,
            neighborAreaMean=1040-area,neighborAreaMax=1040-area,areaToNeighborMean=area/(1040-area),areaToNeighborMax=area/(1040-area),
            neighborPlaneCount=0,neighborCylinderCount=1,neighborCurvedCount=1,convexEdgeCount=0,concaveEdgeCount=0,smoothEdgeCount=1,
            convexEdgeRatio=0.,concaveEdgeRatio=0.,normalNeighborDotMean=1.,normalNeighborDotMin=1.,normalNeighborDotMax=1.,
            neighbors=str(3-fid),edge_types='0',edge_area_ratios=str(area/(1040-area)),edge_neighbor_surface_types='1',shared_edge_lengths='24',edge_dihedral_means='0',edge_dihedral_stds='0'))
    return pd.DataFrame(rows)

class BoundaryRepresentationTests(unittest.TestCase):
    def test_new_schema_excludes_raw_boundary_segmentation_counts(self):
        columns=infer_feature_columns(fixture())
        self.assertNotIn('numEdges',columns)
        self.assertNotIn('uniqueNeighborToEdgeRatio',columns)

    def test_equivalent_edge_subdivision_has_identical_new_model_inputs_and_logits(self):
        one=fixture();four=one.copy();four['numEdges']=[4,8]
        columns=infer_feature_columns(one)
        a,_=build_feature_frame(one,columns);b,_=build_feature_frame(four,columns)
        pd.testing.assert_frame_equal(a,b)
        graphs=[build_graph(f,np.zeros(len(columns)),np.ones(len(columns)),np.zeros(6),np.ones(6),columns) for f in [one,four]]
        torch.testing.assert_close(graphs[0].x,graphs[1].x,rtol=0,atol=0)
        torch.manual_seed(123)
        model=create_model(dict(feature_cols=columns,edge_attr_cols=np.arange(6)),dict(hidden_dim=16,num_layers=4,adapter_dim=24,dropout=0.,local_only=True,preserve_local_geometry=True)).eval()
        with torch.no_grad():torch.testing.assert_close(model(graphs[0]),model(graphs[1]),rtol=0,atol=0)

    def test_old_checkpoint_columns_remain_readable(self):
        frame=fixture();columns=infer_feature_columns(frame)+['numEdges','uniqueNeighborToEdgeRatio']
        features,_=build_feature_frame(frame,columns)
        self.assertEqual(features.numEdges.tolist(),[1.,5.])
        self.assertEqual(features.uniqueNeighborToEdgeRatio.tolist(),[1.,.2])

    @unittest.skipUnless(os.environ.get('BOUNDARY_TEST_DETECTOR'),'Set BOUNDARY_TEST_DETECTOR to run native CAD/export integration')
    def test_native_export_sums_all_arc_segments_between_the_same_faces(self):
        from OCC.Core.Geom import Geom_CylindricalSurface
        from OCC.Core.Geom2d import Geom2d_Ellipse
        from OCC.Core.gp import gp_Ax3,gp_Ax2d,gp_Pnt,gp_Dir,gp_Pnt2d,gp_Dir2d
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace,BRepBuilderAPI_MakeEdge,BRepBuilderAPI_MakeWire
        from OCC.Core.BRepFeat import BRepFeat_SplitShape
        from OCC.Core.BRepLib import breplib
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from cad.rivets import export_step
        project=Path(__file__).resolve().parents[2]
        parent=project/'work/boundary_representation_tests';parent.mkdir(parents=True,exist_ok=True)
        lengths=[]
        with native_directory(parent) as directory:
            directory=Path(directory)
            for segments in [1,4,8]:
                surface=Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0,0,0),gp_Dir(0,0,1)),10.)
                face=BRepBuilderAPI_MakeFace(surface,0.,np.pi,-20.,20.,1e-7).Face()
                curve=Geom2d_Ellipse(gp_Ax2d(gp_Pnt2d(1.,0.),gp_Dir2d(0,1)),4.,.2)
                wire=BRepBuilderAPI_MakeWire()
                for k in range(segments):
                    edge=BRepBuilderAPI_MakeEdge(curve,surface,k*2*np.pi/segments,(k+1)*2*np.pi/segments).Edge()
                    self.assertTrue(breplib.BuildCurve3d(edge,1e-6));wire.Add(edge)
                splitter=BRepFeat_SplitShape(face);splitter.Add(wire.Wire(),face);splitter.Build()
                self.assertTrue(splitter.IsDone());self.assertTrue(BRepCheck_Analyzer(splitter.Shape()).IsValid())
                step=directory/f'{segments}.step';output=directory/f'{segments}.csv';export_step(splitter.Shape(),step)
                run=subprocess.run([os.environ['BOUNDARY_TEST_DETECTOR'],'--predict',str(step),str(output)],cwd=project,capture_output=True,text=True,timeout=90)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                frame=pd.read_csv(output);self.assertEqual(len(frame),2)
                pane=frame.loc[frame.area.idxmin()];shared=float(pane.shared_edge_lengths)
                self.assertAlmostEqual(shared/float(pane.perimeter),1.,delta=2e-5)
                lengths.append(shared)
            np.testing.assert_allclose(lengths,np.repeat(lengths[0],3),rtol=2e-5)

if __name__=='__main__':unittest.main()
