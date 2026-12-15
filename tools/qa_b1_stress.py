"""B1 stress (QA re-test 2): many footage changes (File > Import Footage and Footage
panel Browse...) while frames are queued, offscreen. Exit 0 and "survived" = pass;
a stack overflow (exit -1073741571) = B1.

    python tools/qa_b1_stress.py build/qa/e2e/rolling_shutter/shot.rjt \
        build/qa/shots/nodal_pan/main/exr/nodal_pan_main.1001.exr \
        build/qa/shots/handheld_blur/main/exr/handheld_blur_main.1001.exr 60
"""
import faulthandler
import sys

faulthandler.enable()
import os
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_qa_"))     # not the artist's settings
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton  # noqa: E402

app = QApplication([])
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

proj, a, b, cycles = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
pick = {"next": a}
QFileDialog.getOpenFileName = staticmethod(lambda *x, **k: (pick["next"], ""))
w = MainWindow(Prefs(decode_processes=-1, auto_cpus=False), Hotkeys())     # threads: workers would run this file
w.show()
w.file_open(proj)
browse = [btn for btn in w.dock_footage.findChildren(QPushButton) if btn.text().startswith("Browse")][0]
shown = 0
for n in range(cycles):
    cam = w.active_camera()
    w.playback.seek(cam.first_frame + (n * 7) % 40)          # queue loads + prefetch
    pick["next"] = a if n % 2 else b
    (w.reg["file.import_footage"].trigger if n % 3 else browse.click)()
    for _ in range(n % 4):                                    # sometimes let some callbacks run
        QCoreApplication.processEvents()
    w.playback.seek(cam.first_frame + (n * 13) % 40)
for _ in range(200):
    QCoreApplication.processEvents()
cache = w.plates.cache
print("survived", cycles, "cycles; footage", w.active_camera().footage[-30:],
      "pending", len(getattr(cache, "_pending", {})), "undo steps", w.session.undo_stack.count()
      if hasattr(w.session.undo_stack, "count") else "?", flush=True)
w.session.undo_stack.set_clean()
w.close()
