"""Render 12 additional held-out test aircraft recognition results in native OpenCASCADE.

Each model is rendered in an isolated subprocess so OpenCASCADE's offscreen
Viewer3d OpenGL context never accumulates or corrupts AIS state across models.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from visualization.paper.render_paper_figures import (  # noqa: E402
    FIG_DIR,
    PRED_CSV,
    ROOT,
    dump_exact,
    fit_camera,
    load_prediction_classes,
    load_step_faces,
    show_colored_faces,
)

# 12 diverse held-out test aircraft (zero overlap with Figure 7's E175, F/A-18, DC-10, B787)
GALLERY_CASES = [
    ("A", "Lockheed L-1011", "fig_gallery_l1011.png", "aircraft_046_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("B", "Embraer E195-E2", "fig_gallery_e195.png", "aircraft_029_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("C", "Fokker 50", "fig_gallery_fokker50.png", "aircraft_039_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("D", "Dornier 228", "fig_gallery_do228.png", "aircraft_027_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("E", "Tu-22M3", "fig_gallery_tu22m3.png", "aircraft_069_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("F", "J-20", "fig_gallery_j20.png", "aircraft_044_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("G", "Su-27 Flanker", "fig_gallery_su27.png", "aircraft_064_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("H", "Convair F-102A", "fig_gallery_f102a.png", "aircraft_019_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("I", "PW-5 Smyk", "fig_gallery_pw5.png", "aircraft_052_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("J", "Mitsubishi Zero", "fig_gallery_zero.png", "aircraft_048_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("K", "HondaJet HA-420", "fig_gallery_hondajet.png", "aircraft_042_windows.step", (-0.52, -0.74, 0.42), (0.0, 0.0, 1.0)),
    ("L", "AULIRA 2", "fig_gallery_aulira.png", "AULIRA 2_wing_rivets.step", (-0.74, 0.42, 0.52), (0.0, 1.0, 0.0)),
]

PANEL_SIZE = (1200, 760)
MARGIN = 0.06


def summarize_model_metrics(model_name: str) -> dict:
    import pandas as pd

    df = pd.read_csv(PRED_CSV)
    g = df[df.model_name == model_name]
    n_riv = int((g.true_label == 1).sum())
    n_cos = int((g.true_label == 2).sum())
    tp_r = int(((g.true_label == 1) & (g.pred_label == 1)).sum())
    fp_r = int(((g.true_label != 1) & (g.pred_label == 1)).sum())
    fn_r = int(((g.true_label == 1) & (g.pred_label != 1)).sum())
    tp_c = int(((g.true_label == 2) & (g.pred_label == 2)).sum())
    fp_c = int(((g.true_label != 2) & (g.pred_label == 2)).sum())
    fn_c = int(((g.true_label == 2) & (g.pred_label != 2)).sum())
    bfp = int(((g.true_label == 0) & (g.pred_label != 0)).sum())
    f1_r = (2 * tp_r / (2 * tp_r + fp_r + fn_r)) if (2 * tp_r + fp_r + fn_r) else None
    f1_c = (2 * tp_c / (2 * tp_c + fp_c + fn_c)) if (2 * tp_c + fp_c + fn_c) else None
    acc = float((g.true_label == g.pred_label).mean())
    return {
        "faces": int(len(g)),
        "n_riv": n_riv,
        "n_cos": n_cos,
        "fn_total": int(fn_r + fn_c),
        "bfp": bfp,
        "f1_r": f1_r,
        "f1_c": f1_c,
        "acc": acc,
    }


def render_single(idx: int) -> None:
    from OCC.Display.OCCViewer import Viewer3d

    panel_id, title, out_name, model_name, proj, up = GALLERY_CASES[idx]
    display = Viewer3d()
    display.Create(display_glinfo=False)
    display.SetModeShaded()

    step = ROOT / "data/plane_model/after_two" / model_name
    shape, faces = load_step_faces(step)
    class_map, _ = load_prediction_classes(model_name)
    show_colored_faces(display, faces, class_map, edge_width=1.0)
    fit_camera(display, PANEL_SIZE, proj=proj, up=up, target_shape_or_faces=shape, margin=MARGIN)
    dump_exact(display, FIG_DIR / out_name, PANEL_SIZE)
    print(f"Rendered ({panel_id}) {title} -> {out_name}", flush=True)


def make_contact_sheet(paths, labels, out_path: Path) -> None:
    cols, rows = 3, 4
    cell_w, cell_h = 600, 380
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 40), (245, 247, 250))
    draw = ImageDraw.Draw(sheet)
    for idx, (p, lbl) in enumerate(zip(paths, labels)):
        r, c = divmod(idx, cols)
        with Image.open(p) as im:
            thumb = im.resize((cell_w - 8, cell_h - 32), Image.Resampling.LANCZOS)
        x0, y0 = c * cell_w + 4, r * cell_h + 4
        sheet.paste(thumb, (x0, y0))
        draw.rectangle([x0, y0, x0 + cell_w - 9, y0 + cell_h - 33], outline=(200, 210, 220))
        draw.text((x0 + 8, y0 + cell_h - 26), lbl, fill=(30, 41, 59))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=None, help="Render a single case index in isolation")
    args = parser.parse_args()

    if args.index is not None:
        render_single(args.index)
        return

    manifest = []
    out_paths = []
    sheet_labels = []
    for idx, (panel_id, title, out_name, model_name, _, _) in enumerate(GALLERY_CASES):
        subprocess.run([sys.executable, __file__, "--index", str(idx)], check=True)
        metrics = summarize_model_metrics(model_name)
        manifest.append({"panel": panel_id, "title": title, "file": out_name, "model_name": model_name, **metrics})
        out_paths.append(FIG_DIR / out_name)
        sheet_labels.append(f"({panel_id}) {title} | acc={metrics['acc']*100:.2f}% | BFP={metrics['bfp']}")

    (FIG_DIR / "fig_gallery_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    scratch_sheet = Path(
        r"C:\Users\25117\.gemini\antigravity\brain\06c04320-6466-4fc4-90e5-3b7222d8f4a4\scratch\gallery_contact_sheet.png"
    )
    make_contact_sheet(out_paths, sheet_labels, scratch_sheet)
    print(f"Saved manifest and contact sheet -> {scratch_sheet}")


if __name__ == "__main__":
    main()
