"""Reproducible STEP surface meshing with paired, fixed spatial size controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np


LEVELS = {"coarse": 30.0, "medium": 45.0, "fine": 65.0}


def size_controls(bounds: list[float], level: str) -> dict:
    box = np.asarray(bounds, dtype=float)
    spans = box[3:] - box[:3]
    diagonal = float(np.linalg.norm(spans))
    if box.shape != (6,) or not np.isfinite(box).all() or diagonal <= 0:
        raise ValueError("A finite non-empty reference bounding box is required.")
    maximum = diagonal / LEVELS[level]
    # Two fixed spatial end bands on the original model's longest axis.
    # These are geometric test regions, not claimed to be aerodynamic features.
    axis = int(np.argmax(spans))
    regions = []
    for end in (0, 1):
        low, high = box[:3].copy(), box[3:].copy()
        if end == 0:
            high[axis] = low[axis] + 0.15 * spans[axis]
        else:
            low[axis] = high[axis] - 0.15 * spans[axis]
        regions.append([*low.tolist(), *high.tolist()])
    return {"reference_bounds": box.tolist(), "reference_diagonal": diagonal,
            "level": level, "size_max": maximum, "size_local": maximum * 0.4,
            "size_min": maximum / 100.0, "transition_width": diagonal * 0.08,
            "refinement_regions": regions, "region_policy": "longest-axis end bands, 15% at each end"}


def triangle_statistics(points: np.ndarray, triangles: np.ndarray) -> dict:
    if len(triangles) == 0:
        raise ValueError("The surface mesh has no triangles.")
    vertices = points[triangles]
    edges = np.stack((vertices[:, 1] - vertices[:, 0],
                      vertices[:, 2] - vertices[:, 1],
                      vertices[:, 0] - vertices[:, 2]), axis=1)
    lengths = np.linalg.norm(edges, axis=2)
    area = np.linalg.norm(np.cross(edges[:, 0], -edges[:, 2]), axis=1) / 2
    squared_sum = np.sum(lengths ** 2, axis=1)
    quality = np.divide(4 * math.sqrt(3) * area, squared_sum,
                        out=np.zeros_like(area), where=squared_sum > 0)
    angles = []
    for index in range(3):
        a, b, c = lengths[:, index], lengths[:, (index + 1) % 3], lengths[:, (index + 2) % 3]
        cosine = np.divide(b*b + c*c - a*a, 2*b*c,
                           out=np.ones_like(a), where=b*c > 0)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    minimum_angle = np.min(angles, axis=0)
    size = np.sqrt(4 * area / math.sqrt(3))
    edge_nodes = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    edge_nodes.sort(axis=1)
    owners = np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort((edge_nodes[:, 1], edge_nodes[:, 0]))
    edge_nodes, owners = edge_nodes[order], owners[order]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(edge_nodes, axis=0), axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(edge_nodes)])
    shared = starts[counts == 2]
    first, second = size[owners[shared]], size[owners[shared + 1]]
    ratios = np.maximum(first, second) / np.maximum(np.minimum(first, second), np.finfo(float).tiny)
    return {"triangle_count": len(triangles), "referenced_node_count": len(np.unique(triangles)),
            "degenerate_triangle_count": int(np.sum(area <= 0)),
            "minimum_angle_deg": float(np.min(minimum_angle)),
            "minimum_angle_p05_deg": float(np.quantile(minimum_angle, .05)),
            "mean_ratio_min": float(np.min(quality)),
            "mean_ratio_p05": float(np.quantile(quality, .05)),
            "mean_ratio_median": float(np.median(quality)),
            "adjacent_size_ratio_p95": float(np.quantile(ratios, .95)) if len(ratios) else None,
            "adjacent_size_ratio_max": float(np.max(ratios)) if len(ratios) else None,
            "adjacent_size_ratio_definition": "max/min equivalent equilateral edge length across each shared triangle edge",
            "boundary_mesh_edges": int(np.sum(counts == 1)),
            "nonmanifold_mesh_edges": int(np.sum(counts > 2))}


def configure(gmsh, controls: dict) -> None:
    options = {"General.NumThreads": 1, "Mesh.MaxNumThreads1D": 1,
               "Mesh.MaxNumThreads2D": 1, "Mesh.Algorithm": 5,
               "Mesh.ElementOrder": 1, "Mesh.MeshSizeFromPoints": 0,
               "Mesh.MeshSizeFromCurvature": 16, "Mesh.MeshSizeExtendFromBoundary": 0,
               "Mesh.MeshSizeMin": controls["size_min"],
               "Mesh.MeshSizeMax": controls["size_max"], "Mesh.Smoothing": 5,
               "Mesh.SaveAll": 1, "Mesh.Binary": 1, "Mesh.MshFileVersion": 4.1}
    for key, value in options.items():
        gmsh.option.setNumber(key, value)
    fields = []
    for region in controls["refinement_regions"]:
        tag = gmsh.model.mesh.field.add("Box")
        for name, value in zip(("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax"), region):
            gmsh.model.mesh.field.setNumber(tag, name, value)
        for name, value in {"VIn": controls["size_local"], "VOut": controls["size_max"],
                            "Thickness": controls["transition_width"]}.items():
            gmsh.model.mesh.field.setNumber(tag, name, value)
        fields.append(tag)
    minimum = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(minimum)


def import_step(gmsh, path: Path) -> None:
    for key in ("Geometry.OCCFixDegenerated", "Geometry.OCCFixSmallEdges",
                "Geometry.OCCFixSmallFaces", "Geometry.OCCSewFaces", "Geometry.OCCMakeSolids"):
        gmsh.option.setNumber(key, 0)
    gmsh.model.occ.importShapes(str(path.resolve()), highestDimOnly=False)
    gmsh.model.occ.synchronize()
    if not gmsh.model.getEntities(2):
        raise ValueError("STEP import produced no surfaces.")


def extract_mesh(gmsh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    element_tags, nodes = gmsh.model.mesh.getElementsByType(2)
    tags = np.asarray(tags)
    order = np.argsort(tags)
    sorted_tags = tags[order]
    connectivity = np.asarray(nodes).reshape(-1, 3)
    indices = np.searchsorted(sorted_tags, connectivity)
    if not np.array_equal(sorted_tags[indices], connectivity):
        raise ValueError("Triangle connectivity contains an unknown node.")
    points = np.asarray(coordinates).reshape(-1, 3)[order]
    # Exclude orphan and unused 0D/1D nodes from the saved surface statistics.
    used, inverse = np.unique(indices, return_inverse=True)
    return points[used], inverse.reshape(-1, 3), np.asarray(element_tags)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("--gmsh-module-dir", type=Path)
    parser.add_argument("--controls", type=Path, help="Fixed JSON controls from the original model")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--metrics-only", action="store_true", help="Skip native mesh exports for repeated timing runs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output.exists():
        parser.error("Output already exists; use a new trial directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.gmsh_module_dir:
        sys.path.insert(0, str(args.gmsh_module_dir.resolve()))
    import gmsh
    record = {"step": str(args.step.resolve()), "step_sha256": hashlib.sha256(args.step.read_bytes()).hexdigest(),
              "gmsh_version": gmsh.__version__, "status": "RUNNING", "runs": []}
    gmsh.initialize(["gmsh-pilot", "-nopopup"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.option.setNumber("General.Verbosity", 3)
    gmsh.logger.start()
    try:
        controls = json.loads(args.controls.read_text(encoding="utf-8")) if args.controls else None
        if not args.inspect and controls is None:
            raise ValueError("--controls is required for meshing")
        for repeat in range(1 if args.inspect else args.repeats):
            gmsh.clear()
            record["phase"] = "IMPORTING"
            args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
            started = time.perf_counter()
            import_step(gmsh, args.step)
            record["import_seconds"] = time.perf_counter() - started
            record["imported_bounds"] = list(gmsh.model.getBoundingBox(-1, -1))
            record["cad_surface_count"] = len(gmsh.model.getEntities(2))
            record["cad_volume_count"] = len(gmsh.model.getEntities(3))
            if args.inspect:
                record["status"] = "INSPECTED"
                break
            configure(gmsh, controls)
            record["controls"] = controls
            record["phase"] = "MESHING"
            args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
            started = time.perf_counter()
            gmsh.model.mesh.generate(2)
            elapsed = time.perf_counter() - started
            record["phase"] = "EXTRACTING"
            record["last_mesh_seconds"] = elapsed
            args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
            points, triangles, element_tags = extract_mesh(gmsh)
            statistics = triangle_statistics(points, triangles)
            quality = np.asarray(gmsh.model.mesh.getElementQualities(element_tags, "minSICN"))
            statistics.update({"minSICN_min": float(np.min(quality)),
                               "minSICN_p05": float(np.quantile(quality, .05))})
            missing = []
            for _, tag in gmsh.model.getEntities(2):
                _, ids, _ = gmsh.model.mesh.getElements(2, tag)
                if not any(len(x) for x in ids) and gmsh.model.occ.getMass(2, tag) > controls["reference_diagonal"]**2 * 1e-14:
                    missing.append(tag)
            if missing:
                raise RuntimeError(f"Unmeshed nondegenerate CAD surfaces: {missing}")
            if statistics["degenerate_triangle_count"]:
                raise RuntimeError("Generated mesh contains zero-area triangles")
            record["runs"].append({"repeat": repeat, "mesh_seconds": elapsed,
                                    "import_seconds": record["import_seconds"], **statistics})
            args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
            if repeat == 0 and not args.metrics_only:
                record["phase"] = "WRITING_MESH"
                args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
                gmsh.write(str(args.output.with_suffix(".msh")))
                np.savez_compressed(args.output.with_suffix(".npz"), points=points, triangles=triangles)
        if not args.inspect:
            record["mesh_seconds_median"] = float(np.median([x["mesh_seconds"] for x in record["runs"]]))
            record["status"] = "SUCCESS"
        record["phase"] = "FINISHED"
        returncode = 0
    except Exception as error:
        record.update({"status": "FAILED", "error": str(error), "traceback": traceback.format_exc()})
        returncode = 1
    finally:
        record["gmsh_messages"] = gmsh.logger.get()
        gmsh.logger.stop()
        gmsh.finalize()
        args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"status": record["status"], "output": str(args.output)}))
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
