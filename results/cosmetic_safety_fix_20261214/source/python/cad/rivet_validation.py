"""Conservative STEP endpoint checks using predicted scope, never truth labels."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_ListIteratorOfListOfShape
from OCC.Core.TopoDS import topods

from cad.rivets import face_signature, mapped
from cad.surface_partitions import closed_volume
from geometry.measure import load_step

POLICY_ID = 'rivet-step-scope-v1'


def incidence(shape):
    result = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, result)
    return result


def adjacent_ids(items, faces):
    result = set()
    iterator = TopTools_ListIteratorOfListOfShape(items)
    while iterator.More():
        result.add(faces.FindIndex(iterator.Value()))
        iterator.Next()
    return result


def free_edges(shape, faces):
    edges = incidence(shape)
    count = 0
    for index in range(1, edges.Size()+1):
        edge = topods.Edge(edges.FindKey(index))
        owners = edges.FindFromIndex(index)
        if len(adjacent_ids(owners, faces)) == 1 and not BRep_Tool.Degenerated(edge):
            if not BRep_Tool.IsClosed(edge, topods.Face(owners.First())):
                count += 1
    return count


def correspondence(signatures, candidates, scale, unique=False):
    ids = np.asarray(list(candidates))
    areas = np.asarray([item['area'] for item in candidates.values()])
    centers = np.asarray([item['center'] for item in candidates.values()])
    types = np.asarray([item['surface_type'] for item in candidates.values()])
    matches = {}
    for key, value in signatures.items():
        mask = (types == value['surface_type']) & np.isclose(
            areas, value['area'], rtol=2e-5, atol=max(scale**2*1e-12, 1e-7))
        mask &= np.linalg.norm(centers-value['center'], axis=1) <= max(scale*2e-7, 1e-5)
        matches[key] = ids[mask].tolist()
    if not unique:
        return {key: value for key, value in matches.items() if value}
    # Coincident assembly instances still require distinct output faces.
    owners = {}
    def assign(key, visited):
        for target in matches[key]:
            if target in visited:
                continue
            visited.add(target)
            if target not in owners or assign(owners[target], visited):
                owners[target] = key
                return True
        return False
    for key in sorted(matches, key=lambda item: len(matches[item])):
        assign(key, set())
    return {source: target for target, source in owners.items()}


def validate_rivet_endpoint(source: Path, endpoint: Path, predictions: Path):
    before, after = load_step(source), load_step(endpoint)
    faces, output_faces = mapped(before), mapped(after)
    with predictions.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    predicted = {int(row['face_id']) for row in rows if int(row['pred_label']) == 1}
    covered = [int(row['face_id']) for row in rows]
    if sorted(covered) != list(range(1, faces.Size()+1)):
        raise ValueError('Prediction CSV does not cover the source STEP exactly once')
    protected = set(range(1, faces.Size()+1))-predicted
    edges = incidence(before)
    for index in range(1, edges.Size()+1):
        owners = adjacent_ids(edges.FindFromIndex(index), faces)
        if owners & predicted:
            protected -= owners
    box = Bnd_Box()
    brepbndlib.Add(before, box, False)
    lower, upper = np.asarray(box.Get()).reshape(2, 3)
    scale = float(np.max(upper-lower))
    input_signatures = {i: face_signature(faces.FindKey(i)) for i in range(1, faces.Size()+1)}
    output_signatures = {i: face_signature(output_faces.FindKey(i)) for i in range(1, output_faces.Size()+1)}
    remaining = correspondence({i: input_signatures[i] for i in predicted}, output_signatures, scale)
    kept = correspondence({i: input_signatures[i] for i in protected}, output_signatures, scale, unique=True)
    solids = mapped(before, TopAbs_SOLID)
    selected_solids = 0
    for index in range(1, solids.Size()+1):
        component = mapped(solids.FindKey(index))
        if 0 < component.Size() <= 16 and all(
                faces.FindIndex(component.FindKey(i)) in predicted for i in range(1, component.Size()+1)):
            selected_solids += 1
    before_volume, after_volume = closed_volume(before), closed_volume(after)
    result = dict(policy_id=POLICY_ID, valid=BRepCheck_Analyzer(after).IsValid(),
        faces_before=faces.Size(), faces_after=output_faces.Size(),
        remaining_selected_face_ids=sorted(remaining),
        protected_faces=len(protected), protected_faces_preserved=len(kept),
        missing_protected_face_ids=sorted(protected-set(kept)),
        solids_before=solids.Size(), solids_after=mapped(after, TopAbs_SOLID).Size(),
        fully_selected_solids=selected_solids,
        free_edges_before=free_edges(before, faces), free_edges_after=free_edges(after, output_faces),
        relative_closed_volume_change=abs(after_volume-before_volume)/max(abs(before_volume), 1e-12))
    result['accepted'] = bool(result['valid'] and result['faces_after'] < result['faces_before']
        and len(kept) == len(protected)
        and result['solids_before']-selected_solids == result['solids_after']
        and result['free_edges_after'] <= result['free_edges_before']
        and result['relative_closed_volume_change'] <= .01)
    return result
