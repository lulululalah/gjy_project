"""Label-free thin-pair and connected-group inputs for the face GNN.

These descriptors never assign classes or use neural predictions. Compute them
on the complete aircraft before extracting local training graphs.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

STRUCTURE_FEATURE_COLS = [
    'structureComponentLogFaces', 'structureComponentLogArea',
    'structureComponentAreaFraction', 'structureComponentLargestFraction',
    'structureComponentBroadPairFraction', 'structureComponentThicknessRatio',
    'structurePairAvailable', 'structurePairAreaRatio', 'structurePairGapRatio',
    'structurePairBoundaryCoverage', 'structurePairSideLogCount',
    'structurePairBroadAreaFraction', 'structurePairCompactness',
    'structurePairFaceAreaRatio', 'structurePairFaceIsBroad',
    'structurePairOutwardOffset', 'structurePairAxialAlignment',
    'structurePairSidePlanarFraction', 'structurePairSideCylinderFraction',
    'structurePairSideCurvedFraction',
]
GEOMETRY_COLUMNS = ['id', 'area', 'perimeter', 'surfaceType', 'neighbors',
    'shared_edge_lengths', 'centerX', 'centerY', 'centerZ', 'normalizationScale',
    'normalizationCenterX', 'normalizationCenterY', 'normalizationCenterZ']


def compute_window_structure_features(df):
    missing = set(GEOMETRY_COLUMNS) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f'Window structure needs complete aircraft geometry: {sorted(missing)}')
    frame = df[GEOMETRY_COLUMNS].reset_index(drop=True)
    numeric = frame.drop(columns=['neighbors', 'shared_edge_lengths']).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError('Window structure geometry must be finite')
    ids = frame.id.to_numpy(dtype=float)
    if len(set(ids)) != len(ids) or (ids < 1).any() or not np.equal(ids, ids.astype(int)).all():
        raise ValueError('Window structure needs unique positive integer face IDs')
    if (frame[['area', 'perimeter']] < 0).any().any() or (frame.normalizationScale <= 0).any():
        raise ValueError('Window structure needs nonnegative areas/perimeters and positive scales')
    normalisation = frame[['normalizationScale', 'normalizationCenterX',
                           'normalizationCenterY', 'normalizationCenterZ']].to_numpy(dtype=float)
    if not np.allclose(normalisation, normalisation[0], rtol=1e-10, atol=1e-12):
        raise ValueError('Compute window structure on one consistently normalized aircraft')
    index = {int(face): i for i, face in enumerate(ids)}
    adjacency, lengths = [set() for _ in ids], [{} for _ in ids]
    for i, row in frame.iterrows():
        neighbors = [] if pd.isna(row.neighbors) else list(map(int, str(row.neighbors).split()))
        edges = [] if pd.isna(row.shared_edge_lengths) else list(map(float, str(row.shared_edge_lengths).split()))
        if len(neighbors) != len(edges) or not set(neighbors) <= set(index):
            raise ValueError('Window structure neighbor IDs and lengths do not align')
        if any(not np.isfinite(value) or value < 0 for value in edges):
            raise ValueError('Shared boundary lengths must be finite and nonnegative')
        for face, length in zip(neighbors, edges):
            j = index[face]
            if i != j:
                adjacency[i].add(j)
                adjacency[j].add(i)
                lengths[i][j] = lengths[i].get(j, 0.) + length
    area = frame.area.to_numpy(dtype=float)
    perimeter = frame.perimeter.to_numpy(dtype=float)
    coords = frame[['centerX', 'centerY', 'centerZ']].to_numpy(dtype=float)
    types = frame.surfaceType.to_numpy(dtype=int)
    scale = normalisation[0, 0]
    center = normalisation[0, 1:]
    # Match the existing aircraft-relative inputs; no absolute pose is encoded.
    axis = int(np.argmax(np.ptp(coords, axis=0)))
    result = np.zeros((len(frame), len(STRUCTURE_FEATURE_COLS)), dtype=float)
    remaining = set(range(len(frame)))
    while remaining:
        pending, component = [min(remaining)], []
        while pending:
            face = pending.pop()
            if face not in remaining:
                continue
            remaining.remove(face)
            component.append(face)
            pending.extend(adjacency[face] & remaining)
        group = np.asarray(component, dtype=int)
        total = max(float(area[group].sum()), 1e-12)
        ordered = np.sort(area[group])
        spans = np.sort(np.ptp(coords[group], axis=0))
        thickness = spans[0] / max(spans[-1], 1e-12)
        result[group, :6] = np.column_stack([
            np.full(len(group), np.log1p(len(group))),
            np.full(len(group), np.log(max(total * scale**2, 1e-12))),
            area[group] / total,
            np.full(len(group), ordered[-1] / total),
            np.full(len(group), ordered[-2:].sum() / total),
            np.full(len(group), thickness),
        ])
    # Broad faces share small side faces. This constructs geometric descriptors,
    # including descriptors for background plates; it is not a window detector.
    shared = defaultdict(list)
    for side, neighbors in enumerate(adjacency):
        broad = sorted(face for face in neighbors if area[face] > 0 and area[face] >= area[side])
        for a, b in combinations(broad, 2):
            shared[a, b].append(side)
    best = np.full(len(frame), -1.)
    ties = np.zeros(len(frame), dtype=int)
    for (a, b), sides in shared.items():
        if len(sides) < 2:
            continue
        mean_area = (area[a] + area[b]) / 2
        width = np.sqrt(mean_area)
        displacement = coords[a] - coords[b]
        gap = np.linalg.norm(displacement)
        area_ratio = min(area[a], area[b]) / max(area[a], area[b])
        gap_ratio = gap / width
        coverage = np.mean([min(1., sum(lengths[face].get(s, 0.) for s in sides) /
                                    max(perimeter[face], 1e-12)) for face in [a, b]])
        fraction = (area[a] + area[b]) / (area[a] + area[b] + area[sides].sum())
        score = area_ratio * coverage * fraction / (1 + gap_ratio)
        midpoint = (coords[a] + coords[b]) / 2
        outward = midpoint - center
        outward[axis] = 0.
        outward /= max(np.linalg.norm(outward), 1e-12)
        compactness = np.mean(perimeter[[a, b]]**2 / (4 * np.pi * area[[a, b]]))
        axial = abs(displacement[axis]) / max(gap, 1e-12)
        planar = np.mean(types[sides] == 0)
        cylindrical = np.mean(types[sides] == 1)
        for face in [a, b] + sides:
            values = np.asarray([1., area_ratio, np.log1p(gap_ratio), coverage,
                np.log1p(len(sides)), fraction, np.log1p(compactness),
                area[face] / mean_area, float(face in [a, b]),
                np.dot(coords[face] - midpoint, outward) / width,
                axial, planar, cylindrical, 1. - planar - cylindrical])
            if np.isclose(score, best[face], rtol=1e-12, atol=1e-14):
                # Average geometric ties instead of selecting by native face ID.
                result[face, 6:] = (result[face, 6:] * ties[face] + values) / (ties[face] + 1)
                ties[face] += 1
            elif score > best[face]:
                result[face, 6:], best[face], ties[face] = values, score, 1
    if not np.isfinite(result).all():
        raise ValueError('Non-finite window structure descriptor')
    return pd.DataFrame(result, index=df.index, columns=STRUCTURE_FEATURE_COLS)
