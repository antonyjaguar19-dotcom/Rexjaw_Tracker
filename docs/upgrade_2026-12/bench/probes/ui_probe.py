import os,sys,tempfile,time
os.environ["REXJAW_CONFIG_DIR"]=tempfile.mkdtemp(); sys.path.insert(0,"build")
def main():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    app=QApplication([])
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    out=sys.argv[1]
    win=MainWindow(Prefs(),Hotkeys()); win.resize(1900,1050); win.show()
    win.footage._set_footage(r"E:\QC_3DE_vs_RexJaw\shots\s1_easy\plates\1001.png"); win.playback.seek(1030)
    cam=win.active_camera(); lens=win.session.project.find(cam.lens_id); win.session.set_attr(lens.id,"film_back_w_mm" if hasattr(lens,"film_back_w_mm") else "name",36.0 if hasattr(lens,"film_back_w_mm") else lens.name)
    p=win.extensions["solve_panel"]["panel"]; p.c_focal.setChecked(True)
    d=p
    while d is not None and d.metaObject().className()!="QDockWidget" and "Dock" not in type(d).__name__: d=d.parentWidget()
    if d: d.show(); d.raise_()
    def spin(t):
        e=time.time()+t
        while time.time()<e: app.processEvents(); time.sleep(.01)
    spin(2); seen=[]
    p.solve_progress.connect(lambda a,t:seen.append((round(a,2),t)))
    t=time.time(); p.start_shot(); shots=0
    while p.running and time.time()-t<400:
        spin(.2)
        if shots==0 and time.time()-t>25: win.grab().save(out+"/ui_run.png"); shots=1
    print("time",round(time.time()-t),"steps",len(seen),p.status.text()); spin(1); win.grab().save(out+"/ui_done.png"); p.use_result(); spin(1.5); win.grab().save(out+"/ui_used.png"); p.grab().save(out+"/panel.png")
    pr=win.session.project; print("points",len(list(pr.points())),"solved",sum(q.solved for q in pr.points()),"undo",win.session.undo_stack.depth); print(p.report.toPlainText()[-900:])
    win.session.undo(); print("after undo",len(list(win.session.project.points()))); os._exit(0)

if __name__=='__main__': main()
