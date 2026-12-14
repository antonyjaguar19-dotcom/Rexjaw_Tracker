"""3DE's Autotracking window (F4): its menus and buttons, entry for entry as
3DEqualizer4 has them.

Auto... finds and tracks features over the camera's frame range
(rexjaw/core/track/autotrack.py) with the camera's Autotracking Settings.
The Edit menu draws and edits autotracking masks: polygon masks (Add Mask)
and spline masks (Add New Spline Mask) that tell the autotracker where not
to look; a click inside a mask selects it, a click on a CV selects the CV.
The plate display works as in the Manual Tracking window: the View toggles
are this window's own, read by the same overlays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QMenu, QProgressDialog, QSpinBox)

from rexjaw.core.track import autotrack as AT
from rexjaw.core.track import masks as Mk

from rexjaw.ui.control_window import ControlWindow
from rexjaw.ui.extensions.track_window import MTOptions

ENV = "Autotracking"


@dataclass
class AutotrackingOptions(MTOptions):
    curves: str = "none"
    areas: str = "selected"            # View > Show Tracking Areas: all | selected | none
    show_mask: bool = True


class AutotrackingWindow(ControlWindow):
    title = "Autotracking"

    def __init__(self, window, mt):
        super().__init__(window, AutotrackingOptions())
        self.mt = mt
        self._register()
        self._menus = None
        mt.windows[ENV] = self

    def _register(self) -> None:
        s = dict(script=True)
        # Edit (the autotracking masks)
        self._add("at.add_spline_mask", "Add New Spline Mask", lambda: self.draw_mask(spline=True))
        self._add("at.delete_spline_masks", "Delete Spline Masks", lambda: self.delete_masks(spline=True))
        self._add("at.join_spline_masks", "Join Spline Masks", lambda: self.join_masks(spline=True))
        self._add("at.split_spline_masks", "Split Spline Masks", lambda: self.split_masks(spline=True))
        self._add("at.remove_keyframe", "Remove Keyframe", self.remove_keyframe)
        self._add("at.sync_keyframes", "Synchronize Keyframes", self.sync_keyframes)
        self._add("at.toggle_visibility", "Toggle Visibility State", self.toggle_visibility)
        self._add("at.select_all_cvs", "Select All CVs", self.select_all_cvs)
        self._add("at.delete_cvs", "Delete CVs", self.delete_cvs)
        self._add("at.toggle_linear", "Toggle CV Linear/Spline State", self.toggle_linear)
        self._add("at.add_mask", "Add Mask", lambda: self.draw_mask(spline=False))
        self._add("at.delete_masks", "Delete Masks", lambda: self.delete_masks(spline=False))
        self._add("at.join_masks", "Join Masks", lambda: self.join_masks(spline=False))
        self._add("at.split_masks", "Split Masks", lambda: self.split_masks(spline=False))
        self._add("at.auto", "Auto...", self.auto)
        self._add("at.disable_masks", "Disable Selected Masks", lambda: self.enable_masks(False), **s)
        self._add("at.duplicate_masks", "Duplicate Masks from Previous Camera", self.duplicate_from_previous, **s)
        self._add("at.enable_masks", "Enable All Masks", lambda: self.enable_masks(True), **s)
        self._add("at.copy", "Copy", self.copy_masks, **s)
        self._add("at.transform", "Transform Mask Settings...", self.transform_masks, **s)
        # View
        self._toggle("at.show_fov", "Show FOV", "show_fov")
        cv = self._add("at.curves", "Show Tracking Curves",
                       lambda: self._set("curves", "short" if cv.isChecked() else "none", self.mt._apply_curves),
                       checkable=True)
        self._toggle("at.motion_vectors", "Show Motion Vectors", "motion_vectors")
        self._toggle("at.rshutter", "Show Rolling Shutter Shift", "rshutter", self.mt._changed)
        self._toggle("at.invalid_points", "Show Invalid Points", "invalid_points")
        self._choice("at.infos.", "infos", (("all", "All"), ("selected", "Selected"), ("none", "None")))
        for k, text in (("names", "Show Point Names"), ("keyframe", "Show Keyframe Status"),
                        ("survey", "Show Survey Mode"), ("weight", "Show Weight")):
            self._toggle(f"at.info.{k}", text, f"info_{k}")
        self._choice("at.p3d.", "points3d", (("none", "Not At All"), ("undistorted", "Without Distortion"),
                                             ("distorted", "With Distortion")))
        self._toggle("at.p3d_perspective", "Show 3D Points Perspectively", "perspective3d")
        self._toggle("at.p3d_tracked_only", "Show Tracked 3D Points Only", "tracked3d_only")
        self._choice("at.areas.", "areas", (("all", "All"), ("selected", "Selected"), ("none", "None")),
                     lambda: setattr(self.o, "tracking_boxes", self.o.areas != "none"))
        self._choice("at.points.", "show_points", (("all_groups", "Of All Pointgroups"),
                                                   ("current", "Of Current Pointgroup"),
                                                   ("selected", "Selected Points Only")))
        self._toggle("at.show_mask", "Show Autotracking Mask", "show_mask", self.mt._changed)
        self._toggle("at.full_frame", "Full Frame", "full_frame", self.mt._full_frame_changed)

    # ----------------------------------------------------------------- masks

    @property
    def ctl(self):
        return self.w.track

    def _tool(self):
        t = self.ctl.mask_tool
        t.auto = True
        return t

    def _sel(self, spline: bool | None = None) -> dict:
        t = self._tool()
        ms = Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        return {k: m for k, m in ms.items() if k in t.selected
                and (spline is None or bool(m.get("spline")) == spline)}

    def _run(self, label: str, cmds: list) -> None:
        if cmds:
            self.ctl.session.batch(label, cmds)
            self.ctl.state_changed.emit()

    def draw_mask(self, spline: bool) -> None:
        """Add (Spline) Mask: the mask tool draws autotracking masks: click the
        corners and press Enter (or drag a rectangle)."""
        if self.ctl.camera() is None:
            self.ctl.message("No camera.")
            return
        t = self._tool()
        t.spline = spline
        t.cancel()
        self.w.viewport.set_tool(t)
        self.ctl.message("Click the mask's CVs, Enter or double-click closes it; drag draws a rectangle.")

    def delete_masks(self, spline: bool) -> None:
        sel = self._sel(spline)
        if not sel:
            self.ctl.message("Select the masks to delete.")
            return
        self._run("Delete masks", [Mk.set_mask_cmd(k, None) for k in sel])
        self._tool().selected -= set(sel)

    def join_masks(self, spline: bool) -> None:
        sel = list(self._sel(spline).items())
        if len(sel) < 2:
            self.ctl.message("Select two or more masks to join.")
            return
        joined = sel[0][1]
        for _k, m in sel[1:]:
            joined = Mk.join(joined, m)
        if spline:
            joined["spline"] = True
        cmds = [Mk.set_mask_cmd(k, None) for k, _m in sel[1:]] + [Mk.set_mask_cmd(sel[0][0], joined, "Join masks")]
        self._run("Join masks", cmds)
        self._tool().selected = {sel[0][0]}

    def split_masks(self, spline: bool) -> None:
        cmds = []
        for k, m in self._sel(spline).items():
            parts = Mk.split(m)
            if parts is None:
                continue
            cmds.append(Mk.set_mask_cmd(k, parts[0], "Split masks"))
            cmds.append(Mk.add_mask_cmd(parts[1])[1])
        if not cmds:
            self.ctl.message("Select masks with six or more CVs to split.")
        self._run("Split masks", cmds)

    def remove_keyframe(self) -> None:
        sel = self._sel()
        if not sel:
            self.ctl.message("Remove Keyframe: select spline mask(s) first.")
            return
        f = str(int(self.w.playback.frame))
        cmds = []
        only_one = False
        for k, m in sel.items():
            keys = dict(m.get("keys", {}))
            if f in keys:
                if len(keys) <= 1:
                    only_one = True
                    continue
                keys.pop(f)
                mm = {**m, "keys": keys}
                if "vis_keys" in mm and f in mm["vis_keys"]:
                    vk = dict(mm["vis_keys"])
                    vk.pop(f, None)
                    mm["vis_keys"] = vk
                cmds.append(Mk.set_mask_cmd(k, mm, "Remove mask keyframe"))
        if cmds:
            self._run("Remove mask keyframe", cmds)
            self.ctl.message(f"Removed keyframe at frame {f} from {len(cmds)} mask(s)")
        elif only_one:
            self.ctl.message("Remove Keyframe: cannot remove the only keyframe of a mask.")
        else:
            self.ctl.message(f"Remove Keyframe: no mask keyframe at frame {f}.")

    def sync_keyframes(self) -> None:
        sel = self._sel() or Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        if not sel:
            self.ctl.message("Synchronize Keyframes: no autotracking spline masks.")
            return
        ids = list(sel)
        synced = Mk.sync_keys([sel[k] for k in ids])
        cmds = [Mk.set_mask_cmd(k, m, "Synchronize keyframes")
                for k, m in zip(ids, synced) if m != sel[k]]
        if cmds:
            self._run("Synchronize keyframes", cmds)
            self.ctl.message(f"Synchronized keyframes across {len(cmds)} mask(s)")
        else:
            self.ctl.message("Synchronize Keyframes: mask keyframes already match.")

    def toggle_visibility(self) -> None:
        ms = Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        sel = self._sel() or ms
        if not sel:
            self.ctl.message("Toggle Visibility State: no autotracking spline masks.")
            return
        f = int(self.w.playback.frame)
        cmds = []
        for k, m in sel.items():
            vk = dict(m.get("vis_keys", {}))
            vk[str(f)] = not Mk.mask_visible_at(m, f)
            cmds.append(Mk.set_mask_cmd(k, {**m, "vis_keys": vk}, "Toggle mask visibility"))
        self._run("Toggle mask visibility", cmds)
        self.ctl.message(f"Toggled visibility of {len(cmds)} mask(s) from frame {f}")

    def select_all_cvs(self) -> None:
        t = self._tool()
        sel = self._sel() or Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        if not sel:
            self.ctl.message("Select All CVs: no autotracking spline masks.")
            return
        t.selected = set(sel)
        t.cv_sel = {(k, i) for k, m in sel.items() for i in range(len(next(iter(m["keys"].values()), [])))}
        self.w.viewport.set_tool(t)
        self.ctl.state_changed.emit()
        self.ctl.message(f"Selected {len(t.cv_sel)} CV(s) in {len(sel)} mask(s)")

    def _cvs(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for k, i in self._tool().cv_sel:
            out.setdefault(k, []).append(i)
        return out

    def delete_cvs(self) -> None:
        ms = Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        cmds = []
        for k, idx in self._cvs().items():
            if k in ms:
                m = Mk.delete_cvs(ms[k], idx)
                cmds.append(Mk.set_mask_cmd(k, m, "Delete CVs"))   # under 3 CVs: the mask goes
        self._tool().cv_sel = set()
        if not cmds:
            self.ctl.message("Select the CVs to delete.")
        self._run("Delete CVs", cmds)

    def toggle_linear(self) -> None:
        ms = Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        cmds = []
        for k, idx in self._cvs().items():
            m = ms.get(k)
            if m is None:
                continue
            n = len(next(iter(m["keys"].values()), []))
            lin = (list(m.get("linear", [])) + [False] * n)[:n]
            for i in idx:
                lin[i] = not lin[i]
            cmds.append(Mk.set_mask_cmd(k, {**m, "linear": lin}, "Toggle CV linear"))
        if not cmds:
            self.ctl.message("Select the CVs to toggle.")
        self._run("Toggle CV linear/spline", cmds)

    def enable_masks(self, on: bool) -> None:
        ms = Mk.masks_for(self.ctl.project, self.ctl.camera_id, auto=True)
        sel = ms if on else self._sel()
        if not sel:
            self.ctl.message("Enable All Masks: no autotracking masks." if on
                             else "Disable Selected Masks: select masks first.")
            return
        cmds = [Mk.set_mask_cmd(k, {**m, "enabled": on}) for k, m in sel.items() if m.get("enabled", True) != on]
        if cmds:
            self._run("Enable masks" if on else "Disable masks", cmds)
            self.ctl.message(f"{'Enabled' if on else 'Disabled'} {len(cmds)} mask(s)")
        else:
            self.ctl.message(f"Masks are already {'enabled' if on else 'disabled'}.")

    def duplicate_from_previous(self) -> None:
        p, cam = self.ctl.project, self.ctl.camera()
        if cam is None:
            return
        cams = list(p.cameras)
        i = next(k for k, c in enumerate(cams) if c.id == cam.id)
        if i == 0:
            self.ctl.message("There is no previous camera.")
            return
        prev = cams[i - 1]
        cmds = [Mk.add_mask_cmd({**m, "camera_id": cam.id})[1]
                for m in Mk.masks_for(p, prev.id, auto=True).values()]
        if not cmds:
            self.ctl.message(f"{prev.name} has no autotracking masks.")
        self._run("Duplicate masks from previous camera", cmds)

    def copy_masks(self) -> None:
        sel = self._sel()
        if not sel:
            self.ctl.message("Select the masks to copy.")
            return
        cmds = [Mk.add_mask_cmd({**m, "name": m.get("name", "Mask") + " copy"})[1] for m in sel.values()]
        self._run("Copy masks", cmds)

    def transform_masks(self) -> None:
        """Transform Mask Settings: move, scale and rotate the selected masks
        (all their keys) about their centre at the current frame."""
        sel = self._sel()
        if not sel:
            self.ctl.message("Select the masks to transform.")
            return
        d = QDialog(self.w)
        d.setWindowTitle("Transform Mask Settings")
        f = QFormLayout(d)
        fields = {}
        for key, text, lo, hi, val in (("dx", "Offset X (px)", -1e5, 1e5, 0.0), ("dy", "Offset Y (px)", -1e5, 1e5, 0.0),
                                       ("s", "Scale", 0.01, 100.0, 1.0), ("r", "Rotation (deg)", -360, 360, 0.0)):
            b = QDoubleSpinBox()
            b.setRange(lo, hi)
            b.setDecimals(3)
            b.setValue(val)
            f.addRow(text, b)
            fields[key] = b
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() != QDialog.Accepted:
            return
        v = {k: b.value() for k, b in fields.items()}
        self._run("Transform masks", transform_cmds(sel, self.ctl.frame, **v))

    def auto(self) -> None:
        """Auto...: find and track features with the camera's Autotracking Settings."""
        ctl = self.ctl
        cam = ctl.camera()
        if cam is None:
            ctl.message("No camera.")
            return
        st = AT.AutoSettings.of_camera(cam)
        first, last = ctl.frame_range()
        d = QDialog(self.w)
        d.setWindowTitle("Autotracking")
        f = QFormLayout(d)
        a, b = QSpinBox(), QSpinBox()
        for x, val in ((a, first), (b, last)):
            x.setRange(-10**7, 10**7)
            x.setValue(val)
        f.addRow("First frame", a)
        f.addRow("Last frame", b)
        n = QSpinBox()
        n.setRange(1, 5000)
        n.setValue(st.points)
        f.addRow("Active points/frame", n)
        ml = QSpinBox()
        ml.setRange(2, 10**6)
        ml.setValue(st.min_length)
        f.addRow("Minimum track length", ml)
        luma = QCheckBox()
        luma.setChecked(st.luma)
        f.addRow("Compensate luminance changes", luma)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        if d.exec() != QDialog.Accepted:
            return
        st.points, st.min_length, st.luma = n.value(), ml.value(), luma.isChecked()
        first, last = sorted((a.value(), b.value()))
        source = self.mt._plate_source(cam)

        def get(fr):
            fv = source.get(fr)
            return None if fv is None else fv.rgba

        dlg = QProgressDialog("Autotracking...", "Stop", 0, max(1, last - first), self.w)
        dlg.setMinimumDuration(300)

        def progress(k, total):
            dlg.setValue(k)
            QApplication.processEvents()
            return not dlg.wasCanceled()

        tracks = AT.run(ctl.project, cam, get, first, last, st, progress)
        dlg.close()
        g = ctl.target_group()
        if g is None:
            ctl.message("No camera point group.")
            return
        cmds, made = AT.commands(ctl.project, cam, g, tracks)
        self._run("Autotracking", cmds)
        ctl.message(f"Autotracking: {len(made)} points tracked between frames {first} and {last}.")

    def _sync_checks(self) -> None:
        super()._sync_checks()
        a = self.reg.actions
        cv = a.get("at.curves")
        if cv is not None and cv.isChecked() != (self.o.curves != "none"):
            cv.setChecked(self.o.curves != "none")
        ff = a.get("at.full_frame")
        if ff is not None and ff.isChecked() != self.o.full_frame:
            ff.setChecked(self.o.full_frame)

    def _build(self) -> None:
        P = self._proxy
        edit = self._menu("Edit", [
            "at.add_spline_mask", "at.delete_spline_masks", "at.join_spline_masks", "at.split_spline_masks",
            "at.remove_keyframe", "at.sync_keyframes", "at.toggle_visibility",
            "at.select_all_cvs", "at.delete_cvs", "at.toggle_linear", None,
            "at.disable_masks", "at.duplicate_masks", "at.enable_masks", ("Clipboard", ["at.copy"], True),
            ("Transform Masks", ["at.transform"], True), ("Lock 2D Curve", ["mt.toggle_lock", "mt.unlock_all"], True)])
        view = self._menu("View", [
            "at.show_fov", "at.curves", "at.motion_vectors", "at.rshutter", "at.invalid_points",
            ("Show Point Infos", ["at.infos.all", "at.infos.selected", "at.infos.none"]),
            ("Configure Point Infos", [f"at.info.{k}" for k in ("names", "keyframe", "survey", "weight")]),
            ("Show 3D Points", ["at.p3d.none", "at.p3d.undistorted", "at.p3d.distorted"]),
            "at.p3d_perspective", "at.p3d_tracked_only",
            ("Show Tracking Areas", ["at.areas.all", "at.areas.selected", "at.areas.none"]),
            ("Show Points", ["at.points.all_groups", "at.points.current", "at.points.selected"]),
            "at.show_mask", "mt.images_dragging", None,
            "mt.hide_selected", "mt.toggle_hide", "mt.unhide_all", "mt.unhide_selected"])
        options = self._menu("Options", [P("Enable Image Controls", "view.image_controls")])
        self._menus = (edit, view, options)

    def header_menus(self) -> list[QMenu]:
        """3DE's order: Edit  View  Options  Config."""
        if self._menus is None:
            self._build()
        cfg = getattr(self.w, "view_config_menu", None) or getattr(self.w, "config_menu", None)
        return list(self._menus) + ([cfg] if cfg else [])


def transform_cmds(masks: dict, frame: int, dx: float = 0.0, dy: float = 0.0, s: float = 1.0,
                   r: float = 0.0) -> list:
    """Move, scale and rotate masks about their centre at `frame`, every key."""
    out = []
    a = np.radians(r)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    for k, m in masks.items():
        c = Mk.mask_polygon(m, frame).mean(axis=0)
        out.append(Mk.set_mask_cmd(k, Mk.map_keys(m, lambda p: (p - c) @ R.T + c + (dx, dy)), "Transform masks"))
    return out


def install(window):
    mt = getattr(window, "manual_tracking", None)
    if mt is None:
        return None
    win = AutotrackingWindow(window, mt)
    window.autotracking_window = win
    return win
