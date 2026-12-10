"""The Attribute Editor's button rows (3DE's "Near Point...", "Point #1...",
"Browse...", "Show 3D Model"): what each one does."""
from __future__ import annotations

from PySide6.QtWidgets import QFileDialog

from rexjaw.core.commands import SetAttr


def install(window):
    ed = getattr(window, "attrs", None)
    if ed is None:
        return None
    s = window.session

    def selected_point():
        ctl = getattr(window, "track", None)
        pts = ctl.selected_points() if ctl is not None else []
        if len(pts) != 1:
            window.statusBar().showMessage("Select one point first.", 5000)
            return None
        return pts[0]

    def pick(attr):
        def run(ids):
            p = selected_point()
            if p is not None:
                s.batch(f"Set {attr}", [SetAttr(i, attr, p.id) for i in ids])
        return run

    def pick_motion(k):
        def run(ids):
            p = selected_point()
            if p is None:
                return
            cmds = []
            for i in ids:
                g = s.project.find(i)
                got = (g.motion_point_ids.split() + ["", "", ""])[:3]
                got[k] = p.id
                cmds.append(SetAttr(i, "motion_point_ids", " ".join(x or "-" for x in got)))
            s.batch("Set mocap motion point", cmds)
        return run

    def browse_mask(ids):
        path, _f = QFileDialog.getOpenFileName(window, "Autotracking mask footage", "",
                                               "Images (*.exr *.png *.tif *.tiff *.jpg *.jpeg *.dpx);;All files (*)")
        if not path:
            return
        from rexjaw.core.footage import detect as detect_sequence

        try:
            seq = detect_sequence(path)
            pattern, first, last = seq.pattern, seq.first, seq.last
        except Exception:
            pattern, first, last = path, 1, 1
        cmds = []
        for i in ids:
            cmds += [SetAttr(i, "mask_footage", pattern), SetAttr(i, "mask_start", int(first)),
                     SetAttr(i, "mask_end", int(last)), SetAttr(i, "image_mask_on", True)]
        s.batch("Autotracking mask footage", cmds)

    def toggle_mesh(ids):
        cmds = []
        for i in ids:
            m = s.project.find(i)
            cmds.append(SetAttr(i, "display", "wireframe" if m.display == "hidden" else "hidden"))
        s.batch("Show 3D model", cmds)

    ed.row_actions.update({
        "browse_mask": browse_mask,
        "pick_near": pick("invert_near_id"), "pick_far": pick("invert_far_id"),
        "pick_motion1": pick_motion(0), "pick_motion2": pick_motion(1), "pick_motion3": pick_motion(2),
        "toggle_mesh": toggle_mesh, "pick_snap_point": pick("snap_point_id"),
    })
    return ed.row_actions
