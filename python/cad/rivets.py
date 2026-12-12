"""Solid exterior fastener construction and STEP-bound ground-truth transfer."""
from __future__ import annotations

import math
import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace,BRepBuilderAPI_MakePolygon
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakePrism
from OCC.Core.BRepTools import breptools,BRepTools_ReShape
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.GProp import GProp_GProps
from OCC.Core.STEPControl import STEPControl_Writer,STEPControl_AsIs
from OCC.Core.TopAbs import TopAbs_FACE,TopAbs_SOLID,TopAbs_SHELL,TopAbs_IN,TopAbs_OUT,TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape,TopTools_ListOfShape
from OCC.Core.TopoDS import topods
from OCC.Core.gp import gp_Pnt,gp_Pnt2d,gp_Vec,gp_Dir,gp_Ax2


def mapped(shape,kind=TopAbs_FACE):
    result=TopTools_IndexedMapOfShape();topexp.MapShapes(shape,kind,result);return result


def bounds(shape,frame=None):
    box=Bnd_Box();brepbndlib.AddOptimal(shape,box,False,False);b=np.asarray(box.Get()).reshape(2,3)
    if frame is None:return b
    corners=np.asarray([[x,y,z] for x in b[:,0] for y in b[:,1] for z in b[:,2]])@np.asarray(frame).T
    return np.stack([corners.min(0),corners.max(0)])


def face_signature(face):
    prop=GProp_GProps();brepgprop.SurfaceProperties(face,prop,1e-8,False);p=prop.CentreOfMass()
    return dict(area=abs(prop.Mass()),center=[p.X(),p.Y(),p.Z()],surface_type=int(BRepAdaptor_Surface(topods.Face(face)).GetType()))


def match_signatures(signatures,shape,scale):
    """Require one-to-one geometry matches after STEP reorders native faces."""
    faces=mapped(shape);cache={i:face_signature(faces.FindKey(i)) for i in range(1,faces.Size()+1)};used=set();result={}
    for key,signature in signatures.items():
        matches=[]
        for fid,value in cache.items():
            if fid in used or value['surface_type']!=signature['surface_type']:continue
            if not np.isclose(value['area'],signature['area'],rtol=2e-5,atol=max(scale**2*1e-12,1e-7)):continue
            if np.linalg.norm(np.asarray(value['center'])-signature['center'])>max(scale*2e-7,1e-5):continue
            matches.append(fid)
        if len(matches)!=1:raise ValueError(f'Ambiguous STEP face correspondence: {key}, {matches}')
        result[key]=matches[0];used.add(matches[0])
    return result,cache


def sample_face(face,frame,grid=19):
    surface=BRepAdaptor_Surface(face);u0,u1,v0,v1=breptools.UVBounds(face);result=[]
    for s in np.linspace(.035,.965,grid):
        for t in np.linspace(.035,.965,grid):
            u=u0+(u1-u0)*s;v=v0+(v1-v0)*t
            if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),1e-7).State()!=TopAbs_IN:continue
            props=BRepLProp_SLProps(surface,u,v,1,1e-7)
            if not props.IsNormalDefined():continue
            n=props.Normal()
            if face.Orientation()==TopAbs_REVERSED:n.Reverse()
            normal=np.array([n.X(),n.Y(),n.Z()]);local_normal=normal@np.asarray(frame).T
            if local_normal[2]<.70:continue
            p=surface.Value(u,v);point=np.array([p.X(),p.Y(),p.Z()])
            result.append(dict(uv=[u,v],point=point.tolist(),normal=normal.tolist(),local=(point@np.asarray(frame).T).tolist()))
    return result


def choose_wings(shape,protected,frame):
    faces=mapped(shape);solids=mapped(shape,TopAbs_SOLID);owners={};candidates=[]
    global_box=bounds(shape,frame);spans=global_box[1]-global_box[0];mid=global_box.mean(0)
    for sid in range(1,solids.Size()+1):
        local=mapped(solids.FindKey(sid))
        for j in range(1,local.Size()+1):owners[faces.FindIndex(local.FindKey(j))]=sid
    exterior=[]
    for fid,sid in owners.items():
        if fid in protected:continue
        face=topods.Face(faces.FindKey(fid));box=bounds(face,frame);size=box[1]-box[0]
        reach=max(abs(box[0,1]-mid[1]),abs(box[1,1]-mid[1]))
        points=sample_face(face,frame,7)
        if len(points)<3:continue
        sig=face_signature(face)
        score=sig['area']*(size[1]/spans[1])**.8
        candidate=dict(face_id=fid,solid_id=sid,score=score,box=box.tolist(),signature=sig)
        exterior.append(candidate)
        if size[1]<spans[1]*.055 or reach<spans[1]*.14 or size[0]<spans[0]*.015:continue
        if size[2]>max(size[0]*.38,spans[2]*.36):continue
        # The largest lifting surface dominates; a short rear tail receives a
        # mild penalty rather than relying on model-name-specific face IDs.
        x=(box.mean(0)[0]-global_box[0,0])/max(spans[0],1e-8)
        if x>.75:score*=.45
        candidates.append(candidate|dict(score=score))
    selected=[]
    for side in [-1,1]:
        eligible=[c for c in candidates if (np.asarray(c['box'])[1,1]-mid[1] if side>0 else mid[1]-np.asarray(c['box'])[0,1])>spans[1]*.15]
        if not eligible:
            eligible=[c for c in candidates if (np.asarray(c['box'])[1,1]-mid[1] if side>0 else mid[1]-np.asarray(c['box'])[0,1])>spans[1]*.10]
        if not eligible:
            eligible=[c for c in exterior if (np.asarray(c['box'])[1,1]-mid[1] if side>0 else mid[1]-np.asarray(c['box'])[0,1])>spans[1]*.015]
        if not eligible:raise ValueError(f'No closed-solid exterior candidate for side {side}')
        best=max(eligible,key=lambda c:c['score']);box=np.asarray(best['box'])
        reach=box[1,1]-mid[1] if side>0 else mid[1]-box[0,1]
        selected.append(best|dict(side=side,minimum_side_offset=min(spans[1]*.10,reach*.65),host_policy='closed_solid_exterior'))
    return selected,global_box,owners


def placements_for_wing(shape,host,frame,global_box,used_points):
    faces=mapped(shape);solids=mapped(shape,TopAbs_SOLID);face=topods.Face(faces.FindKey(host['face_id']))
    if host['solid_id']<=0:raise ValueError('Rivets require a closed-solid host')
    solid=solids.FindKey(host['solid_id'])
    points=sample_face(face,frame,27);side=host['side'];middle=global_box.mean(0);span=global_box[1]-global_box[0]
    points=[p for p in points if side*(p['local'][1]-middle[1])>host.get('minimum_side_offset',span[1]*.10)]
    if not points:raise ValueError('Upper wing samples do not cover the selected side')
    signed=np.asarray([side*(p['local'][1]-middle[1]) for p in points]);near,far=np.quantile(signed,[.06,.94]);result=[]
    solid_box=bounds(solid,frame);thickness=max(solid_box[1,2]-solid_box[0,2],span.max()*1e-6)
    radius=min(span[1]*.00015,math.sqrt(host['signature']['area'])*.0024,thickness*.20)
    radius=max(radius,span.max()*2e-6);height=radius*.65
    for row,fraction in enumerate([.22,.72]):
        for along in [.12,.36,.60,.84]:
            y=near+(far-near)*along;distance=np.abs(signed-y);band=[p for p,d in zip(points,distance) if d<=max((far-near)*.09,float(distance.min())*1.05)]
            x0,x1=np.quantile([p['local'][0] for p in band],[.05,.95]);x=x0+(x1-x0)*fraction
            ordered=sorted(band,key=lambda p:((p['local'][0]-x)/max(x1-x0,1e-6))**2+((side*(p['local'][1]-middle[1])-y)/max(far-near,1e-6))**2)
            for p in ordered:
                point=np.asarray(p['point']);normal=np.asarray(p['normal'])
                if any(np.linalg.norm(point-other)<radius*5 for other in used_points):continue
                depth=radius*.35;inside=False
                for _ in range(6):
                    a=point-normal*depth;b=point+normal*height*.5
                    if (BRepClass3d_SolidClassifier(solid,gp_Pnt(*a),1e-7).State()==TopAbs_IN and
                        BRepClass3d_SolidClassifier(solid,gp_Pnt(*b),1e-7).State()==TopAbs_OUT):inside=True;break
                    depth*=.5
                if not inside:continue
                entry=p|dict(host_face_id=host['face_id'],solid_id=host['solid_id'],side=side,radius=radius,height=height,embed_depth=depth,
                             footprint='hexagon' if len(result)%4==3 else 'round',row=row)
                result.append(entry);used_points.append(point);break
    if len(result)<4:raise ValueError(f'Insufficient safe wing placements: {len(result)}')
    return result


def make_rivet(placement):
    point=np.asarray(placement['point']);normal=np.asarray(placement['normal']);base=point-normal*placement['embed_depth'];height=placement['height']+placement['embed_depth'];r=placement['radius']
    axis=gp_Ax2(gp_Pnt(*base),gp_Dir(*normal))
    if placement['footprint']=='round':return BRepPrimAPI_MakeCylinder(axis,r,height).Shape()
    first=np.array([axis.XDirection().X(),axis.XDirection().Y(),axis.XDirection().Z()]);second=np.cross(normal,first);polygon=BRepBuilderAPI_MakePolygon()
    for k in range(6):
        angle=math.pi/6+k*math.pi/3;polygon.Add(gp_Pnt(*(base+r*(first*math.cos(angle)+second*math.sin(angle)))))
    polygon.Close();face=BRepBuilderAPI_MakeFace(polygon.Wire()).Face()
    return BRepPrimAPI_MakePrism(face,gp_Vec(*(normal*height))).Shape()


def fuse_wing(solid,placements):
    tools=[];tool_list=TopTools_ListOfShape();arguments=TopTools_ListOfShape();arguments.Append(solid)
    for p in placements:
        tool=make_rivet(p);tools.append(tool);tool_list.Append(tool)
    fuse=BRepAlgoAPI_Fuse();fuse.SetArguments(arguments);fuse.SetTools(tool_list);fuse.SetNonDestructive(True);fuse.SetFuzzyValue(1e-7);fuse.Build()
    if not fuse.IsDone() or fuse.Shape().IsNull():raise ValueError('Wing/rivet fusion failed')
    result=fuse.Shape()
    if not BRepCheck_Analyzer(result).IsValid() or mapped(result,TopAbs_SOLID).Size()!=1:raise ValueError('Rivets did not fuse into one valid wing solid')
    final=mapped(result);labels={}
    for number,tool in enumerate(tools):
        ids=set();tool_faces=mapped(tool)
        for j in range(1,tool_faces.Size()+1):
            f=tool_faces.FindKey(j);k=final.FindIndex(f)
            if k:ids.add(k)
            for altered in list(fuse.Modified(f))+list(fuse.Generated(f)):
                k=final.FindIndex(altered)
                if k:ids.add(k)
        if len(ids)<2:raise ValueError('Cannot bind all exposed rivet surfaces to construction history')
        if any(k in labels for k in ids):raise ValueError('Rivet instances overlap')
        for k in ids:labels[k]=number
    return result,[(final.FindKey(fid),placements[index]) for fid,index in labels.items()]


def inject(shape,placements):
    if any(p['solid_id']<=0 for p in placements):raise ValueError('Rivets require a closed-solid host; independent fasteners are not allowed')
    solids=mapped(shape,TopAbs_SOLID);replace=BRepTools_ReShape();rivet_faces=[]
    for sid in sorted({p['solid_id'] for p in placements if p['solid_id']>0}):
        selected=[p for p in placements if p['solid_id']==sid];result,faces=fuse_wing(solids.FindKey(sid),selected)
        replacement=mapped(result,TopAbs_SOLID).FindKey(1);replace.Replace(solids.FindKey(sid),replacement);rivet_faces.extend(faces)
    result=replace.Apply(shape)
    if not BRepCheck_Analyzer(result).IsValid():raise ValueError('Reassembled aircraft is not default B-Rep valid')
    if mapped(result,TopAbs_SOLID).Size()!=solids.Size():raise ValueError('Unexpected aircraft solid count')
    if mapped(result,TopAbs_SHELL).Size()!=mapped(shape,TopAbs_SHELL).Size():raise ValueError('Unexpected aircraft shell count')
    return result,rivet_faces


def export_step(shape,path):
    writer=STEPControl_Writer();writer.Transfer(shape,STEPControl_AsIs)
    if writer.Write(str(path))!=1:raise ValueError('STEP export failed')
