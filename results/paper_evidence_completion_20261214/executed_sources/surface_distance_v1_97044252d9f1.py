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

    def distance(self,point):
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
        from OCC.Core.gp import gp_Pnt
        point=np.asarray(point,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Finite 3D point required')
        delta=np.maximum(np.maximum(self.boxes[:,0]-point,point-self.boxes[:,1]),0.)
        lower=np.einsum('ij,ij->i',delta,delta)
        vertex=BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float,point))).Vertex();best=np.inf
        for index in np.argsort(lower,kind='stable'):
            if lower[index]>best*best*(1+1e-14)+1e-24:break
            query=BRepExtrema_DistShapeShape(vertex,self.faces[index]);query.Perform()
            if not query.IsDone():raise RuntimeError('Native point-to-face distance failed')
            best=min(best,float(query.Value()))
            if best<=1e-12:break
        if not np.isfinite(best):raise RuntimeError('No native face distance found')
        return best
