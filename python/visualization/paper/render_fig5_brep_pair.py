"""Render matched real OpenCASCADE input and predicted E175 B-Rep views for Figure 5."""

from __future__ import annotations

import sys
from pathlib import Path
from OCC.Display.OCCViewer import Viewer3d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from visualization.paper.render_paper_figures import (  # noqa: E402
    FIG_DIR,
    ROOT,
    dump_exact,
    fit_camera,
    load_prediction_classes,
    load_step_faces,
    show_colored_faces,
)

MODEL = "aircraft_030_windows.step"
SIZE = (1200, 720)
PROJ = (-0.46, -0.66, 0.59)
UP = (0.0, 0.0, 1.0)
MARGIN = 0.05


def main() -> None:
    display = Viewer3d()
    display.Create(display_glinfo=False)
    display.SetModeShaded()

    step = ROOT / "data/plane_model/after_two" / MODEL
    shape, faces = load_step_faces(step)

    # 1. Raw unlabelled input B-Rep (uniform neutral CAD grey)
    uniform_bg = {fid: "background" for fid in faces}
    show_colored_faces(display, faces, uniform_bg, edge_width=1.2)
    fit_camera(display, SIZE, proj=PROJ, up=UP, target_shape_or_faces=shape, margin=MARGIN)
    dump_exact(display, FIG_DIR / "fig5_e175_input.png", SIZE)
    print("Rendered fig5_e175_input.png", flush=True)

    # 2. Matched direct softmax argmax predictions (Background / Rivet / Cosmetic)
    pred_map, _ = load_prediction_classes(MODEL)
    show_colored_faces(display, faces, pred_map, edge_width=1.2)
    fit_camera(display, SIZE, proj=PROJ, up=UP, target_shape_or_faces=shape, margin=MARGIN)
    dump_exact(display, FIG_DIR / "fig5_e175_output.png", SIZE)
    print("Rendered fig5_e175_output.png", flush=True)


if __name__ == "__main__":
    main()
