"""Remove cosmetic partitions while retaining their original supporting skin."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import BRepTools_ReShape, breptools
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_WIRE
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_ListIteratorOfListOfShape
from OCC.Core.TopoDS import topods

from cad.rivets import bounds, export_step, mapped
from geometry.measure import load_step

# Match the existing native-face correspondence precision for imported splines.
RELATIVE_INTEGRAL_TOLERANCE = 2e-5


def area(shape):
    properties = GProp_GProps()
    brepgprop.SurfaceProperties(shape, properties, 1e-8, False)
    return abs(properties.Mass())


def closed_volume(shape):
    properties = GProp_GProps()
    brepgprop.VolumeProperties(shape, properties, 1e-9, True, False)
    return abs(properties.Mass())


def same_support(patch, host, tolerance):
    surface = BRepAdaptor_Surface(topods.Face(patch))
    host_surface = BRep_Tool.Surface(topods.Face(host))
    u0, u1, v0, v1 = breptools.UVBounds(topods.Face(patch))
    maximum = 0.0
    for u in np.linspace(u0, u1, 5):
        for v in np.linspace(v0, v1, 5):
            projection = GeomAPI_ProjectPointOnSurf(surface.Value(float(u), float(v)), host_surface)
            if projection.NbPoints() == 0:
                return False, None
            maximum = max(maximum, projection.LowerDistance())
            if maximum > tolerance:
                return False, maximum
    return True, maximum


def remove_partitions(shape, selected_ids, require_all=True):
    """Heal complete same-support islands on hosts reached by raw predictions.

    The recognition labels are not expanded. A host is rebuilt as one skin
    region, so all of its coincident filled trimming loops are merged together.
    Open holes and noncoincident walls remain unchanged.
    """
    faces = mapped(shape)
    selected = set(map(int, selected_ids))
    if not selected or min(selected) < 1 or max(selected) > faces.Size():
        raise ValueError('Expected nonempty native face identifiers within the input STEP')
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError('Surface partition removal requires a valid input B-Rep')
    limits = bounds(shape)
    tolerance = max(float(np.linalg.norm(limits[1] - limits[0])) * 1e-8, 1e-6)
    edge_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_faces)

    def neighbours(edges):
        result = set()
        for edge in edges:
            if not edge_faces.Contains(edge):
                continue
            iterator = TopTools_ListIteratorOfListOfShape(edge_faces.FindFromKey(edge))
            while iterator.More():
                result.add(faces.FindIndex(iterator.Value()))
                iterator.Next()
        return result

    def items(shape, kind):
        values = mapped(shape, kind)
        return [values.FindKey(i) for i in range(1, values.Size() + 1)]

    hosts = set()
    for fid in selected:
        adjacent = neighbours(items(faces.FindKey(fid), TopAbs_EDGE)) - {fid}
        if len(adjacent) == 1:
            host = next(iter(adjacent))
            if host not in selected:
                hosts.add(host)

    replacements = BRepTools_ReShape()
    builder = BRep_Builder()
    removed = set()
    records = []
    for host_id in sorted(hosts):
        host = topods.Face(faces.FindKey(host_id))
        outer = breptools.OuterWire(host)
        keep = []
        patches = []
        distances = []
        for wire in items(host, TopAbs_WIRE):
            if wire.IsSame(outer):
                keep.append(wire)
                continue
            edges = items(wire, TopAbs_EDGE)
            candidates = neighbours(edges) - {host_id}
            patch_id = next(iter(candidates)) if len(candidates) == 1 else None
            if patch_id is not None:
                patch = faces.FindKey(patch_id)
                patch_edges = mapped(patch, TopAbs_EDGE)
                complete = patch_edges.Size() == len(edges) and all(patch_edges.Contains(e) for e in edges)
                coincident, deviation = same_support(patch, host, tolerance) if complete else (False, None)
            else:
                coincident = False
            if coincident:
                patches.append(patch_id)
                distances.append(deviation)
            else:
                keep.append(wire)
        if not set(patches) & selected:
            continue
        # EmptyCopied retains the exact surface, location and pcurve bindings.
        # MakeFace(surface, outer_wire) can invalidate imported spline skins.
        replacement = topods.Face(host.EmptyCopied())
        for wire in keep:
            builder.Add(replacement, wire)
        if not BRepCheck_Analyzer(replacement).IsValid():
            raise ValueError(f'Rebuilt skin F{host_id} is invalid')
        before_area = area(host) + sum(area(faces.FindKey(fid)) for fid in patches)
        after_area = area(replacement)
        if abs(after_area - before_area) > max(before_area * RELATIVE_INTEGRAL_TOLERANCE, tolerance ** 2):
            raise ValueError(f'Skin F{host_id} changes surface area')
        replacements.Replace(host, replacement)
        for fid in patches:
            replacements.Remove(faces.FindKey(fid))
        removed.update(patches)
        records.append(dict(host_face_id=host_id, merged_patch_ids=patches,
                            maximum_support_distance=max(distances), area_before=before_area,
                            area_after=after_area))
    if not removed or (require_all and not selected <= removed):
        raise ValueError('Predictions are not all removable same-support partitions: ' +
                         str(sorted(selected - removed)))
    result = replacements.Apply(shape)
    output_faces = mapped(result)
    if output_faces.Size() != faces.Size() - len(removed) or not BRepCheck_Analyzer(result).IsValid():
        raise ValueError('Partition removal did not produce the expected valid B-Rep')
    touched = removed | {r['host_face_id'] for r in records}
    if any(not output_faces.Contains(faces.FindKey(i)) for i in range(1, faces.Size()+1) if i not in touched):
        raise ValueError('An unrelated native face changed during partition removal')
    if not np.allclose(bounds(result), limits, rtol=0, atol=tolerance):
        raise ValueError('Partition removal changed the airframe bounding box')
    solids = mapped(shape, TopAbs_SOLID)
    if mapped(result, TopAbs_SOLID).Size() != solids.Size():
        raise ValueError('Partition removal changed the solid count')
    volumes = []
    for sid in range(1, solids.Size()+1):
        solid = solids.FindKey(sid)
        solid_faces = mapped(solid)
        if not any(solid_faces.Contains(faces.FindKey(fid)) for fid in touched):
            continue
        before, after = closed_volume(solid), closed_volume(replacements.Apply(solid))
        if abs(after-before) > max(before*RELATIVE_INTEGRAL_TOLERANCE, tolerance**3):
            raise ValueError(f'Partition removal changes closed-solid volume {sid}')
        volumes.append(dict(solid_id=sid, before=before, after=after))
    return result, dict(method='same-support skin partition reconstruction',
        selected_face_ids=sorted(selected), removed_face_ids=sorted(removed),
        retained_selected_face_ids=sorted(selected-removed),
        additional_coincident_partitions=sorted(removed-selected), hosts=records,
        support_tolerance=tolerance, faces_before=faces.Size(), faces_after=output_faces.Size(),
        relative_integral_tolerance=RELATIVE_INTEGRAL_TOLERANCE,
        ordinary_brep_valid=True, untouched_native_faces_preserved=faces.Size()-len(touched),
        solid_count_preserved=solids.Size(), closed_solid_volumes=volumes,
        bounding_box_preserved=True, recognition_labels_modified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_step', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('output_step', type=Path)
    parser.add_argument('--record', type=Path)
    parser.add_argument('--allow-partial', action='store_true',
                        help='Keep unsupported predictions and merge only verified same-support partitions')
    args = parser.parse_args()
    if args.input_step.resolve() == args.output_step.resolve():
        raise ValueError('Input and output STEP paths must differ')
    shape = load_step(args.input_step)
    predictions = pd.read_csv(args.predictions)
    ids = predictions.face_id.astype(int)
    if ids.duplicated().any() or set(ids) != set(range(1, mapped(shape).Size()+1)):
        raise ValueError('Predictions do not cover the exact input native face domain')
    result, record = remove_partitions(shape, ids[predictions.pred_label == 2],
                                       require_all=not args.allow_partial)
    args.output_step.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_step.with_name(args.output_step.stem+'.'+uuid.uuid4().hex+'.candidate.step')
    try:
        export_step(result, temporary)
        reloaded = load_step(temporary)
        if not BRepCheck_Analyzer(reloaded).IsValid() or mapped(reloaded).Size() != record['faces_after']:
            raise ValueError('Exported STEP failed B-Rep or face-count readback')
        if not np.allclose(bounds(reloaded), bounds(result), rtol=0, atol=record['support_tolerance']):
            raise ValueError('Exported STEP changed the airframe bounds')
        temporary.replace(args.output_step)
    finally:
        temporary.unlink(missing_ok=True)
    record.update(input_step=str(args.input_step), output_step=str(args.output_step),
        input_sha256=hashlib.sha256(args.input_step.read_bytes()).hexdigest(),
        predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(args.output_step.read_bytes()).hexdigest(),
        exported_step_readback_valid=True)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(record, indent=2), flush=True)
    return 0
