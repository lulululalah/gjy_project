"""Check exported cosmetic edits without consulting ground-truth labels."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.TopAbs import TopAbs_SOLID, TopAbs_WIRE, TopAbs_EDGE
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.TopoDS import topods

from cad.rivets import bounds, face_signature, mapped
from cad.rivet_validation import adjacent_ids, correspondence, free_edges, incidence
from cad.surface_partitions import closed_volume
from geometry.measure import load_step

POLICY_ID = 'cosmetic-step-scope-v1'


def protected_support(first, second, tolerance):
    first, second = topods.Face(first), topods.Face(second)
    surfaces = [BRep_Tool.Surface(face) for face in [first, second]]
    limits = [breptools.UVBounds(face) for face in [first, second]]
    samples = []
    for surface, (a, b, c, d) in zip(surfaces, limits):
        points = []
        for u in np.linspace(a, b, 5):
            row = []
            for v in np.linspace(c, d, 5):
                point = surface.Value(float(u), float(v))
                row.append([point.X(), point.Y(), point.Z()])
            points.append(row)
        samples.append(np.asarray(points))
    # STEP may reverse or exchange surface parameters without moving the face.
    candidates = [samples[1], samples[1].transpose(1, 0, 2)]
    distances = [float(np.max(np.linalg.norm(samples[0]-candidate[::du, ::dv], axis=2)))
                 for candidate in candidates for du in [1, -1] for dv in [1, -1]]
    maximum = min(distances)
    return maximum <= tolerance, maximum


def validate_cosmetic_endpoint(source: Path, endpoint: Path, predictions: Path,
                               partition_record=None):
    before, after = load_step(source), load_step(endpoint)
    faces, output = mapped(before), mapped(after)
    with predictions.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row['face_id']) for row in rows) != list(range(1, faces.Size()+1)):
        raise ValueError('Prediction CSV must cover the source STEP exactly once')
    selected = {int(row['face_id']) for row in rows if int(row['pred_label']) == 2}
    editable = set(selected)
    if partition_record:
        editable.update(partition_record['removed_face_ids'])
        editable.update(item['host_face_id'] for item in partition_record['hosts'])
    # Embedded windows may include a small frame solid; their other faces belong
    # to the same CAD operation even when only a glass face was classified.
    solids = mapped(before, TopAbs_SOLID)
    editable_solids = 0
    window_centers = []
    for index in range(1, solids.Size()+1):
        component = mapped(solids.FindKey(index))
        ids = {faces.FindIndex(component.FindKey(i)) for i in range(1, component.Size()+1)}
        if ids & selected and component.Size() <= 16:
            editable.update(ids)
            editable_solids += 1
            if ids <= selected:
                properties = GProp_GProps()
                brepgprop.SurfaceProperties(solids.FindKey(index), properties)
                center = properties.CentreOfMass()
                window_centers.append(np.array([center.X(), center.Y(), center.Z()]))
    edges = incidence(before)
    for index in range(1, edges.Size()+1):
        owners = adjacent_ids(edges.FindFromIndex(index), faces)
        if owners & selected:
            editable.update(owners)
    limits = bounds(before)
    scale = float(np.max(limits[1]-limits[0]))
    tolerance = max(float(np.linalg.norm(limits[1]-limits[0]))*1e-8, 1e-6)
    edited_hosts = set()
    if window_centers:
        radius = float(np.linalg.norm(limits[1]-limits[0]))*.03
        for fid in range(1, faces.Size()+1):
            if fid in editable:
                continue
            host = topods.Face(faces.FindKey(fid))
            outer = breptools.OuterWire(host)
            wires = mapped(host, TopAbs_WIRE)
            for index in range(1, wires.Size()+1):
                wire = wires.FindKey(index)
                if wire.IsSame(outer):
                    continue
                properties = GProp_GProps()
                brepgprop.LinearProperties(wire, properties)
                center = properties.CentreOfMass()
                point = np.array([center.X(), center.Y(), center.Z()])
                if any(np.linalg.norm(point-anchor) <= radius for anchor in window_centers):
                    edited_hosts.add(fid)
                    boundary = mapped(wire, TopAbs_EDGE)
                    for edge_id in range(1, boundary.Size()+1):
                        index = edges.FindIndex(boundary.FindKey(edge_id))
                        if index > 0:
                            editable.update(adjacent_ids(edges.FindFromIndex(index), faces))
        editable.update(edited_hosts)
    protected = set(range(1, faces.Size()+1))-editable
    signatures = [{i: face_signature(items.FindKey(i)) for i in range(1, items.Size()+1)}
                  for items in [faces, output]]
    kept = correspondence({i: signatures[0][i] for i in protected}, signatures[1], scale, unique=True)
    deviations = []
    failed = []
    for fid, target in kept.items():
        first, second = faces.FindKey(fid), output.FindKey(target)
        consistent, deviation = protected_support(first, second, tolerance)
        if not consistent:
            failed.append(fid)
        deviations.append(deviation)
    failed_hosts = []
    for fid in edited_hosts:
        candidates = [target for target, value in signatures[1].items()
                      if value['surface_type'] == signatures[0][fid]['surface_type']]
        if not any(protected_support(faces.FindKey(fid), output.FindKey(target), tolerance)[0]
                   for target in candidates):
            failed_hosts.append(fid)
    volume_before, volume_after = closed_volume(before), closed_volume(after)
    result = dict(policy_id=POLICY_ID, valid=BRepCheck_Analyzer(after).IsValid(),
        faces_before=faces.Size(), faces_after=output.Size(),
        protected_faces=len(protected), protected_faces_preserved=len(kept),
        missing_protected_face_ids=sorted(protected-set(kept)),
        failed_protected_surface_face_ids=failed,
        edited_host_face_ids=sorted(edited_hosts), failed_host_support_face_ids=failed_hosts,
        maximum_protected_support_deviation=max(deviations, default=0.),
        support_tolerance=tolerance, support_sampling='corresponding 5x5 UV grids, allowing parameter reversals/exchanges',
        free_edges_before=free_edges(before, faces), free_edges_after=free_edges(after, output),
        solids_before=solids.Size(), solids_after=mapped(after, TopAbs_SOLID).Size(),
        editable_small_solids=editable_solids,
        bounding_box_preserved=bool(np.allclose(bounds(after), limits, rtol=0, atol=tolerance)),
        relative_closed_volume_change=abs(volume_after-volume_before)/max(volume_before, 1e-12),
        recognition_labels_modified=False)
    result['accepted'] = bool(result['valid'] and result['faces_after'] < result['faces_before']
        and result['free_edges_after'] <= result['free_edges_before']
        and len(kept) == len(protected) and not failed and not failed_hosts
        and result['solids_before']-editable_solids <= result['solids_after'] <= result['solids_before']
        and result['bounding_box_preserved'] and result['relative_closed_volume_change'] <= .01)
    return result
