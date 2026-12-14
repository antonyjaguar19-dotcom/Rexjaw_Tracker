import os, sys, tempfile
def main():
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp()
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.environments import BY_NAME
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(2560, 1350); w.show()
    w.file_open("E:/QC_3DE_vs_RexJaw/shots/s1_easy/rexjaw_gt/s1_easy.rjt")
    for _ in range(40): app.processEvents()
    out = "E:/QC_3DE_vs_RexJaw/parity/env_rexjaw"; os.makedirs(out, exist_ok=True)
    for name in ("Default", "Tracking", "Overview", "Tracking Only", "Autotracking", "Timeline", "Lens",
                 "Motion Curves", "Orientation", "Lineup"):
        w.reg.actions[BY_NAME[name].aid].trigger()
        for _ in range(60): app.processEvents()
        w.grab().save(f"{out}/{name.replace(' ', '')}.png")
        print(name)
    w.session.undo_stack.set_clean()
    os._exit(0)
if __name__ == "__main__":
    main()
