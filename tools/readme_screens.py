"""Take the README screenshots: RexJaw on screen with a solved shot, one image
per environment (python tools/readme_screens.py <project.rjt> <out dir>)."""
import os
import sys
import tempfile


def main() -> None:
    project, out = sys.argv[1], sys.argv[2]
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp()
    os.makedirs(out, exist_ok=True)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui import theme
    from rexjaw.ui.environments import BY_NAME
    from rexjaw.ui.main_window import MainWindow

    theme.apply(app, os.environ.get("REXJAW_LOOK", "studio"))
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.setGeometry(40, 40, 1920, 1080)
    w.show()
    w.file_open(project)
    import numpy as np

    pts = np.array([p.pos for p in w.session.project.points() if p.solved]
                    , float).reshape(-1, 3)
    if len(pts):           # a crate among the solved points, sized to the point cloud
        lo, hi = np.percentile(pts, 10, 0), np.percentile(pts, 90, 0)
        size = float(np.max(hi - lo)) * 0.15 / 100.0
        c = np.median(pts, 0)
        w.session.add_mesh("primitive:cube", name="Crate", translate=tuple(float(v) for v in c),
                           scale=(size, size, size))

    def pump(n=80):
        for _ in range(n):
            app.processEvents()

    pump()
    for env, name in (("Tracking", "basic"), ("Lineup", "lineup"), ("Orientation", "orientation"),
                      ("Lens", "edit_distortion"), ("Motion Curves", "motion_curves"), ("Overview", "overview")):
        w.reg.actions[BY_NAME[env].aid].trigger()
        pump(120)
        img = app.primaryScreen().grabWindow(w.winId())
        img.scaledToWidth(1600, Qt.SmoothTransformation).save(os.path.join(out, f"{name}.jpg"), "JPG", 88)
        print(name, flush=True)
    w.session.undo_stack.set_clean()
    os._exit(0)


if __name__ == "__main__":
    main()
