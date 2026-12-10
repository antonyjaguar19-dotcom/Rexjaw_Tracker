"""Screenshot RexJaw with each solved QC project open, for the side by side
comparison with 3DE's window (tools/qc/run_3de.py saves the 3DE ones).

    python tools/qc/screens_rexjaw.py ROOT OUT_DIR [--tag rexjaw_gt] [--frame 1036]
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--tag", default="rexjaw_gt")
    ap.add_argument("--frame", type=int, default=1036)
    a = ap.parse_args()
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp(prefix="rexjaw_qc_")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui import theme
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.viewport import set_default_gl_format

    set_default_gl_format()
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in Path(a.root).iterdir() if (p / a.tag).is_dir()):
        rjt = d / a.tag / f"{d.name}.rjt"
        if not rjt.exists():
            continue
        win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
        win.resize(1600, 1000)
        win.show()
        win.file_open(str(rjt))
        win.playback.seek(a.frame)
        t0 = time.time()
        while time.time() - t0 < 6.0:
            app.processEvents()
            time.sleep(0.02)
        win.raise_()
        win.activateWindow()
        app.processEvents()
        time.sleep(0.5)
        app.primaryScreen().grabWindow(win.winId()).save(str(out / f"{d.name}_rexjaw.png"))
        print(d.name, "ok", flush=True)
        win.session.undo_stack.clear()
        win.close()
        win.deleteLater()
        app.processEvents()
    os._exit(0)


if __name__ == "__main__":
    main()
