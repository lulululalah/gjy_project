"""Nearest native boundary-surface queries with conservative AABB pruning.

Finite samples do not certify a continuous CAD Hausdorff distance.
"""
from __future__ import annotations
import numpy as np


class NativeSurfaceIndex:
    """Prune native face-distance queries only with conservative bounding boxes."""
    def __init__(self,shape,padding):
        from OCC.Core.Bnd import Bnd_Box
        from OCC.Core.BRepBndLib import brepbndlib
        from OCC.Core.TopExp import topexp
        from OCC.Core.TopAbs import TopAbs_FACE
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape
        from OCC.Core.TopoDS import topods
        if padding<=0 or not np.isfinite(padding):raise ValueError('Positive finite box padding required')
        indexed=TopTools_IndexedMapOfShape();topexp.MapShapes(shape,TopAbs_FACE,indexed)
        self.faces=[];boxes=[]
        for i in range(1,indexed.Size()+1):
            face=topods.Face(indexed.FindKey(i));box=Bnd_Box();brepbndlib.AddOptimal(face,box,False,False)
            if box.IsVoid():raise ValueError('Void face bounding box')
            self.faces.append(face);boxes.append(np.array(box.Get()).reshape(2,3))
        if not self.faces:raise ValueError('Surface has no faces')
        self.boxes=np.asarray(boxes);self.boxes[:,0]-=padding;self.boxes[:,1]+=padding
        self.projectors={}
        self.projection_tolerance=max(1e-10,padding*.01)

    def _surface_distance(self,index,point):
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepTools import breptools
        from OCC.Core.BRepClass import BRepClass_FaceClassifier
        from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCC.Core.Extrema import Extrema_ExtAlgo_Tree,Extrema_ExtAlgo_Grad
        from OCC.Core.TopAbs import TopAbs_IN,TopAbs_ON
        from OCC.Core.gp import gp_Pnt2d
        if index not in self.projectors:
            bounds=breptools.UVBounds(self.faces[index]);projector=None
            if np.isfinite(bounds).all():
                surface=BRep_Tool.Surface(self.faces[index]);tools=[]
                for algorithm in [Extrema_ExtAlgo_Tree,Extrema_ExtAlgo_Grad]:
                    tool=GeomAPI_ProjectPointOnSurf()
                    tool.Init(surface,*bounds,self.projection_tolerance,algorithm);tools.append(tool)
                projector=(surface,np.asarray(bounds),tools)
            self.projectors[index]=projector
        projector=self.projectors[index]
        if projector is None:return np.inf
        surface,bounds,tools=projector;candidates=[];best=np.inf
        for tool in tools:
            tool.Perform(point)
            candidates.extend((float(tool.Distance(j)),tool.Parameters(j)) for j in range(1,tool.NbPoints()+1))
        for _,parameters in sorted(candidates,key=lambda item:item[0]):
            distance,parameters=self._refine_projection(surface,point,bounds,parameters)
            uv=gp_Pnt2d(*parameters)
            if BRepClass_FaceClassifier(self.faces[index],uv,1e-7).State() in [TopAbs_IN,TopAbs_ON]:
                best=min(best,distance)
                if best<=self.projection_tolerance:break
        return best

    def _refine_projection(self,surface,target,bounds,parameters):
        """Refine native UV candidates without leaving the bounded support."""
        from OCC.Core.gp import gp_Pnt,gp_Vec
        uv=np.asarray(parameters,dtype=float);position=np.asarray(target.Coord())
        distance=float(surface.Value(*map(float,uv)).Distance(target))
        for _ in range(30):
            if distance<=self.projection_tolerance:break
            point=gp_Pnt();du=gp_Vec();dv=gp_Vec()
            try:surface.D1(*map(float,uv),point,du,dv)
            except RuntimeError:break
            jacobian=np.column_stack([du.Coord(),dv.Coord()])
            residual=np.asarray(point.Coord())-position
            if not np.isfinite(jacobian).all():break
            try:step=np.linalg.lstsq(jacobian,residual,rcond=None)[0]
            except np.linalg.LinAlgError:break
            if not np.isfinite(step).all():break
            improved=False
            for factor in 2.**(-np.arange(12)):
                trial=np.clip(uv-factor*step,bounds[[0,2]],bounds[[1,3]])
                candidate=float(surface.Value(*map(float,trial)).Distance(target))
                if candidate<distance:
                    uv=trial;distance=candidate;improved=True;break
            if not improved:break
        return distance,uv

    def distance(self,point):
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
        from OCC.Core.gp import gp_Pnt
        point=np.asarray(point,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Finite 3D point required')
        delta=np.maximum(np.maximum(self.boxes[:,0]-point,point-self.boxes[:,1]),0.)
        lower=np.einsum('ij,ij->i',delta,delta)
        native_point=gp_Pnt(*map(float,point))
        vertex=BRepBuilderAPI_MakeVertex(native_point).Vertex();best=np.inf
        for index in np.argsort(lower,kind='stable'):
            if lower[index]>best*best*(1+1e-14)+1e-24:break
            # Face extrema can miss a valid periodic-surface projection. Add
            # trim-checked surface solutions before querying boundary edges.
            best=min(best,self._surface_distance(int(index),native_point))
            if best<=1e-12:break
            query=BRepExtrema_DistShapeShape(vertex,self.faces[index]);query.Perform()
            if not query.IsDone():raise RuntimeError('Native point-to-face distance failed')
            best=min(best,float(query.Value()))
            if best<=1e-12:break
        if not np.isfinite(best):raise RuntimeError('No native face distance found')
        return best
