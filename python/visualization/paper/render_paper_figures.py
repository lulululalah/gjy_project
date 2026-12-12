"""Render publication-grade native OpenCASCADE figures for Figure 1 and Section 6.1."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from OCC.Core.Aspect import Aspect_TOL_SOLID
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.gp import gp_Pnt
from OCC.Core.Graphic3d import Graphic3d_MaterialAspect, Graphic3d_NOM_PLASTER
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Prs3d import Prs3d_LineAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.BRep import BRep_Tool
from OCC.Display.OCCViewer import Viewer3d

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "paper/manuscript/figures"
PRED_CSV = ROOT / "model/final_detection_model/evaluation/predictions.csv"

# Refined publication palette (matching TikZ legend swatches)
PALETTE = {
    "background": Quantity_Color(0.89, 0.91, 0.94, Quantity_TOC_RGB),
    "rivet": Quantity_Color(0.07, 0.36, 0.92, Quantity_TOC_RGB),
    "cosmetic": Quantity_Color(0.96, 0.56, 0.09, Quantity_TOC_RGB),
    "fn": Quantity_Color(0.86, 0.11, 0.42, Quantity_TOC_RGB),
    "bfp": Quantity_Color(0.48, 0.19, 0.80, Quantity_TOC_RGB),
}
EDGE_COLOR = Quantity_Color(0.05, 0.07, 0.10, Quantity_TOC_RGB)


def load_step_faces(step_path: Path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        raise RuntimeError(f"Failed to read STEP: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    faces = {idx: topods.Face(fmap.FindKey(idx)) for idx in range(1, fmap.Size() + 1)}
    return shape, faces


def load_semantic_labels(label_path: Path):
    data = json.loads(label_path.read_text(encoding="utf-8"))
    out = {}
    for row in data["faces"]:
        sem = row["semantic"]
        if sem in ("surface_feature", "window", "decal"):
            out[int(row["face_id"])] = "cosmetic"
        elif sem == "rivet":
            out[int(row["face_id"])] = "rivet"
        else:
            out[int(row["face_id"])] = "background"
    return out


def load_prediction_classes(model_name: str):
    df = pd.read_csv(PRED_CSV)
    sub = df[df.model_name == model_name]
    if sub.empty:
        raise ValueError(f"Model not found in predictions.csv: {model_name}")
    classes = {}
    probs = {}
    for _, row in sub.iterrows():
        fid = int(row.face_id)
        t = int(row.true_label)
        p = int(row.pred_label)
        probs[fid] = float(row.prob_surface_feature)
        if t == p:
            classes[fid] = {0: "background", 1: "rivet", 2: "cosmetic"}[p]
        elif t == 0 and p != 0:
            classes[fid] = "bfp"
        elif t != 0 and p == 0:
            classes[fid] = "fn"
        else:
            classes[fid] = "fn"
    return classes, probs


def normalize(vec):
    v = np.asarray(vec, dtype=float)
    n = np.linalg.norm(v)
    if n <= 1e-12:
        raise ValueError("Zero vector")
    return v / n


def camera_basis(proj, up):
    d = normalize(proj)
    u0 = normalize(up)
    r = normalize(np.cross(u0, d))
    u = normalize(np.cross(d, r))
    return r, u, d


def shape_vertices(shape_or_faces, edge_samples=24):
    pts = []
    if isinstance(shape_or_faces, dict):
        items = list(shape_or_faces.values())
    else:
        items = [shape_or_faces]
    for item in items:
        exp_e = TopExp_Explorer(item, TopAbs_EDGE)
        while exp_e.More():
            edge = topods.Edge(exp_e.Current())
            try:
                curve = BRepAdaptor_Curve(edge)
                t0, t1 = curve.FirstParameter(), curve.LastParameter()
                if math.isfinite(t0) and math.isfinite(t1) and abs(t1 - t0) > 1e-9:
                    for k in range(edge_samples):
                        t = t0 + (t1 - t0) * (k / edge_samples)
                        p = curve.Value(t)
                        pts.append((p.X(), p.Y(), p.Z()))
            except Exception:
                pass
            exp_e.Next()
        if not pts:
            exp = TopExp_Explorer(item, TopAbs_VERTEX)
            while exp.More():
                p = BRep_Tool.Pnt(topods.Vertex(exp.Current()))
                pts.append((p.X(), p.Y(), p.Z()))
                exp.Next()
    if not pts:
        raise ValueError("No vertices or edge points found")
    return np.asarray(pts, dtype=float)


def fit_camera(display, size, proj, up, target_shape_or_faces, margin=0.08):
    w, h = size
    aspect = w / h
    r, u, d = camera_basis(proj, up)
    pts = shape_vertices(target_shape_or_faces)
    rx = pts @ r
    uy = pts @ u
    dz = pts @ d
    cx = 0.5 * (rx.min() + rx.max())
    cy = 0.5 * (uy.min() + uy.max())
    cz = 0.5 * (dz.min() + dz.max())
    center = cx * r + cy * u + cz * d
    span_x = max(rx.max() - rx.min(), 1e-4)
    span_y = max(uy.max() - uy.min(), 1e-4)
    scale = max(span_y, span_x / aspect) * (1.0 + margin)

    requested = size
    for _ in range(4):
        display.SetSize(*requested)
        display.OnResize()
        display.View.SetAt(*center.tolist())
        display.View.SetProj(*d.tolist())
        display.View.SetUp(*u.tolist())
        display.View.Camera().SetScale(float(scale))
        display.Repaint()
        tmp = FIG_DIR / ".probe_size.png"
        tmp.unlink(missing_ok=True)
        display.View.Dump(str(tmp))
        hdr = tmp.read_bytes()[:24]
        tmp.unlink(missing_ok=True)
        actual = (int.from_bytes(hdr[16:20], "big"), int.from_bytes(hdr[20:24], "big"))
        if actual == size:
            break
        requested = (requested[0] + size[0] - actual[0], requested[1] + size[1] - actual[1])
    return display.View.Camera()


def dump_exact(display, path: Path, size):
    from PIL import Image
    requested = size
    for _ in range(4):
        display.SetSize(*requested)
        display.OnResize()
        display.Repaint()
        tmp = path.with_name(path.stem + ".tmp.png")
        tmp.unlink(missing_ok=True)
        if not display.View.Dump(str(tmp)):
            continue
        with Image.open(tmp) as im:
            im.verify()
            actual = im.size
        if actual == size:
            tmp.replace(path)
            return
        tmp.unlink(missing_ok=True)
        requested = (requested[0] + size[0] - actual[0], requested[1] + size[1] - actual[1])
    raise RuntimeError(f"Could not export exact size {size} for {path}")


def show_colored_faces(display, faces, class_map, edge_width=1.0):
    display.EraseAll()
    display.set_bg_gradient_color([255, 255, 255], [255, 255, 255])
    display.SetOrthographicProjection()
    display.default_drawer.SetFaceBoundaryDraw(True)
    boundary = Prs3d_LineAspect(EDGE_COLOR, Aspect_TOL_SOLID, edge_width)
    display.default_drawer.SetFaceBoundaryAspect(boundary)
    mat = Graphic3d_MaterialAspect(Graphic3d_NOM_PLASTER)
    for fid, face in faces.items():
        cls = class_map[fid]
        col = PALETTE[cls]
        ais = display.DisplayShape(face, color=col, transparency=0.0, update=False)[0]
        ais.SetMaterial(mat)
        ais.SetColor(col)
        ais.Attributes().SetFaceBoundaryAspect(boundary)
        ais.Attributes().SetFaceBoundaryDraw(True)
        display.Context.Redisplay(ais, False)


def project_box_uv(camera, faces_dict):
    pts = shape_vertices(faces_dict)
    us, vs = [], []
    for x, y, z in pts:
        ndc = camera.Project(gp_Pnt(float(x), float(y), float(z)))
        us.append(0.5 * (ndc.X() + 1.0))
        vs.append(0.5 * (ndc.Y() + 1.0))
    return {
        "u_min": float(min(us)),
        "u_max": float(max(us)),
        "v_min": float(min(vs)),
        "v_max": float(max(vs)),
        "u_center": float(0.5 * (min(us) + max(us))),
        "v_center": float(0.5 * (min(vs) + max(vs))),
    }


def render_figure1(display):
    step = ROOT / "data/plane_model/after_two/Gulfstream G280 v17_wing_rivets.step"
    labels_path = ROOT / "data/plane_model/label/Gulfstream G280 v17_wing_rivets.labels.json"
    shape, faces = load_step_faces(step)
    labels = load_semantic_labels(labels_path)
    show_colored_faces(display, faces, labels, edge_width=1.0)

    # 1. Elevated 3/4 teaser view showing +Z windows, +Z tail G280 decal, and upper wing
    teaser_size = (2400, 1250)
    cam = fit_camera(display, teaser_size, proj=(-0.22, 0.38, 0.90), up=(0.0, 1.0, 0.0),
                     target_shape_or_faces=shape, margin=0.06)
    dump_exact(display, FIG_DIR / "fig1_g280_teaser_iso.png", teaser_size)

    # Identify +Z window faces around middle cabin (face 142 and its two neighbours)
    win_candidates = []
    for fid, f in faces.items():
        if labels[fid] != "cosmetic":
            continue
        gp = GProp_GProps()
        brepgprop.SurfaceProperties(f, gp)
        c = gp.CentreOfMass()
        if c.Z() > 5.0 and -35.0 < c.X() < 15.0 and 5.0 < c.Y() < 12.0:
            win_candidates.append((fid, c.X(), c.Y(), c.Z()))
    win_candidates.sort(key=lambda t: t[1])
    # Pick 3 middle windows
    mid = len(win_candidates) // 2
    win_fids = [t[0] for t in win_candidates[max(0, mid - 1): min(len(win_candidates), mid + 2)]]

    # Identify G280 tail decal faces
    decal_fids = [294, 327, 361, 378]

    # Identify a visible +Z upper-wing rivet cluster around face 578 (8.14, -1.33, 47.09)
    # Find all rivet faces within distance 1.5 of face 578 center
    gp_r = GProp_GProps()
    brepgprop.SurfaceProperties(faces[578], gp_r)
    rc = gp_r.CentreOfMass()
    rivet_cluster = []
    for fid, f in faces.items():
        if labels[fid] != "rivet":
            continue
        gp2 = GProp_GProps()
        brepgprop.SurfaceProperties(f, gp2)
        c2 = gp2.CentreOfMass()
        if math.dist((rc.X(), rc.Y(), rc.Z()), (c2.X(), c2.Y(), c2.Z())) < 2.0:
            rivet_cluster.append(fid)

    manifest = {
        "teaser_size": teaser_size,
        "decal_uv": project_box_uv(cam, {fid: faces[fid] for fid in decal_fids}),
        "window_uv": project_box_uv(cam, {fid: faces[fid] for fid in win_fids}),
        "rivet_uv": project_box_uv(cam, {fid: faces[fid] for fid in rivet_cluster}),
        "window_fids": win_fids,
        "rivet_fids": rivet_cluster,
    }
    (FIG_DIR / "fig1_teaser_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. Clean Decal close-up
    panel_size = (1000, 720)
    fit_camera(display, panel_size, proj=(-0.10, 0.08, 0.99), up=(0.0, 1.0, 0.0),
               target_shape_or_faces={fid: faces[fid] for fid in decal_fids}, margin=0.45)
    dump_exact(display, FIG_DIR / "fig1_g280_decal_clean.png", panel_size)

    # 3. Clean 3-Window close-up on curved fuselage
    fit_camera(display, panel_size, proj=(-0.16, 0.14, 0.98), up=(0.0, 1.0, 0.0),
               target_shape_or_faces={fid: faces[fid] for fid in win_fids}, margin=0.30)
    dump_exact(display, FIG_DIR / "fig1_g280_window_clean.png", panel_size)

    # 4. Clean 3D Oblique Rivet close-up
    show_colored_faces(display, faces, labels, edge_width=1.4)
    fit_camera(display, panel_size, proj=(0.24, 0.72, 0.65), up=(0.0, 0.0, 1.0),
               target_shape_or_faces={fid: faces[fid] for fid in rivet_cluster}, margin=2.2)
    dump_exact(display, FIG_DIR / "fig1_g280_rivet_clean.png", panel_size)
    print("Figure 1 renders complete.", flush=True)


def render_section6_results(display):
    test_cases = [
        ("fig_res_e175_pred.png", "aircraft_030_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0), 0.06),
        ("fig_res_fa18_pred.png", "aircraft_036_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0), 0.06),
        ("fig_res_dc10_pred.png", "27- DC-10 SolidWorks stp igs_DC 10_wing_rivets.step", (-0.82, 0.34, 0.46), (0.0, 1.0, 0.0), 0.06),
        ("fig_res_b787_pred.png", "aircraft_095_b787.step", (0.84, -0.38, 0.38), (0.0, 0.0, 1.0), 0.06),
    ]
    res_size = (1600, 960)
    res_manifest = {}

    for out_name, model_name, proj, up, margin in test_cases:
        step = ROOT / "data/plane_model/after_two" / model_name
        shape, faces = load_step_faces(step)
        class_map, probs = load_prediction_classes(model_name)
        show_colored_faces(display, faces, class_map, edge_width=1.0)
        fit_camera(display, res_size, proj=proj, up=up, target_shape_or_faces=shape, margin=margin)
        dump_exact(display, FIG_DIR / out_name, res_size)
        print(f"Rendered {out_name}", flush=True)

        if model_name == "aircraft_095_b787.step":
            # Close-up of exterior cabin window face 280 at (41.20, 7.05, 17.98)
            win_fid = 280
            win_face = faces[win_fid]
            win_size = (900, 600)
            cam_w = fit_camera(display, win_size, proj=(0.98, 0.0, 0.20), up=(0.0, 0.0, 1.0),
                               target_shape_or_faces={win_fid: win_face}, margin=0.85)
            dump_exact(display, FIG_DIR / "fig_res_b787_window_closeup.png", win_size)

            # Sample 4 equidistant curve points (at 0, 1/4, 1/2, 3/4 of edge parameter span)
            exp = TopExp_Explorer(win_face, TopAbs_EDGE)
            arc_uvs = []
            if exp.More():
                edge = topods.Edge(exp.Current())
                curve = BRepAdaptor_Curve(edge)
                t0, t1 = curve.FirstParameter(), curve.LastParameter()
                for frac in (0.0, 0.25, 0.50, 0.75):
                    pt = curve.Value(t0 + frac * (t1 - t0))
                    ndc = cam_w.Project(pt)
                    arc_uvs.append({"u": float(0.5 * (ndc.X() + 1.0)), "v": float(0.5 * (ndc.Y() + 1.0))})
            res_manifest["b787_window"] = {
                "face_id": win_fid,
                "prob_surface_feature": probs[win_fid],
                "size": win_size,
                "arc_split_uvs": arc_uvs,
                "window_uv": project_box_uv(cam_w, {win_fid: win_face}),
            }

    (FIG_DIR / "fig_res_manifest.json").write_text(json.dumps(res_manifest, indent=2), encoding="utf-8")
    print("Section 6.1 renders complete.", flush=True)


def main():
    display = Viewer3d()
    display.Create(display_glinfo=False)
    display.SetModeShaded()
    render_figure1(display)
    render_section6_results(display)


if __name__ == "__main__":
    main()
