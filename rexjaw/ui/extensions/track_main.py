"""2D tracking in the main window: actions, hotkeys, menus, the run controller.

This module installs everything; the panels, tools and overlays live in the
other track_*.py modules. Runs use rexjaw.core.track.TrackRun: planned here,
executed in a worker thread (frames decoded through the window's PlateManager
at full resolution), and committed as one undo step when they finish or are
stopped.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QPlainTextEdit, QTextEdit

from rexjaw.core.commands import AddNode
from rexjaw.core.scene import Camera, Point, PointGroup
from rexjaw.core.track import data as D
from rexjaw.core.track.engine import PlateSource, TrackRun

log = logging.getLogger("rexjaw.track")
DIRECTIONS = {"forward": "Forward Only", "backward": "Backward Only", "both": "Forward + Backward"}


class FieldKeys(QObject):
    """Page Up and Page Down stay with a text or number field while it has the
    keyboard. Qt does this for letters, but not for these two keys."""

    def __init__(self, parent):
        super().__init__(parent)
        QApplication.instance().focusChanged.connect(self._moved)

    def _moved(self, old, new) -> None:
        try:
            if old is not None:
                old.removeEventFilter(self)
            if isinstance(new, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
                new.installEventFilter(self)
        except RuntimeError:       # the widget is already gone
            pass

    def eventFilter(self, _w, e) -> bool:
        # 3DE's shortcuts on Return (next sequence camera) and Up / Down (previous / next
        # point) also belong to the field being typed in
        if e.type() == QEvent.ShortcutOverride and e.key() in (
                Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Up, Qt.Key_Down) \
                and not e.modifiers():
            e.accept()
            return True
        return False


class TrackController(QObject):
    """Shared state of the tracking UI (one per window)."""

    progress = Signal(dict)       # emitted from the worker thread (queued to the UI)
    run_finished = Signal(object)
    run_started = Signal(object)
    state_changed = Signal()      # selection, current point, modes

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session = window.session
        self.run: TrackRun | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._error: Exception | None = None
        self.live: dict = {}            # point id -> ((x, y), quality) during a run
        self.live_frame: int | None = None
        self.direction = "forward"      # Direction menu: forward | backward | both
        self.follow = True              # move the playhead with the run
        self.manual_mode = False
        self.new_tracker = True         # Track menu: New Tracker (off: the classic one)
        self.center_2d = False          # Center 2D toggle
        self.show_names = False         # names and errors only on selected points
        self.show_trails = True
        self.trail_frames = 12
        self.show_all_boxes = False
        self.last_summary = ""
        self.progress.connect(self._on_progress)
        self.state_changed.connect(self.center_view)
        window.playback.frame_changed.connect(self.center_view)
        window.browser.selection_changed.connect(lambda _ids: self.state_changed.emit())
        window.active_camera_changed.connect(lambda _c: self.state_changed.emit())

    # ------------------------------------------------------------ context

    @property
    def project(self):
        return self.session.project

    def camera(self) -> Camera | None:
        return self.window.active_camera()

    @property
    def camera_id(self) -> str:
        cam = self.camera()
        return cam.id if cam else ""

    @property
    def frame(self) -> int:
        return int(self.window.playback.frame)

    def frame_range(self) -> tuple[int, int]:
        pb = self.window.playback
        return int(pb.first), int(pb.last)

    def selected_points(self) -> list[Point]:
        return D.target_points(self.project, self.window.browser.selected_ids())

    def current_point(self) -> Point | None:
        p = self.project
        for nid in self.window.browser.selected_ids():
            n = p.try_find(nid)
            if isinstance(n, Point):
                return n
        return None

    def select(self, ids: list[str]) -> None:
        self.window.browser.select(list(ids))

    def target_group(self) -> PointGroup | None:
        return self.window._target_group()

    def plate_size(self) -> tuple[int, int] | None:
        cam = self.camera()
        pi = self.window.plates.plate(cam.footage) if cam else None
        return None if pi is None else (pi.info.width, pi.info.height)

    def display_lut(self, cam: Camera):
        colors = self.window.colors
        if colors is None or self.window.plates.buffering():
            return None          # no transform, or baked into the image buffers already
        space = cam.input_colorspace or colors.default_input(cam.footage or "x.exr")
        try:
            return colors.display_lut(space, self.window.display, self.window.view)
        except Exception as exc:  # broken colour config: track on the plain plate
            log.warning("Tracking without display transform: %s", exc)
            return None

    def batch(self, label: str, cmds) -> None:
        cmds = list(cmds)
        if cmds:
            self.session.batch(label, cmds)

    def editable(self, points) -> list[Point]:
        out = [p for p in points if not D.is_locked(p)]
        if len(out) < len(points):
            self.message(f"{len(points) - len(out)} locked point(s) left unchanged")
        return out

    def message(self, text: str, ms: int = 5000) -> None:
        self.window.statusBar().showMessage(text, ms)

    # ----------------------------------------------------------- tracking

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def track(self, direction: str, point_ids: list[str] | None = None,
              frames: tuple[int, int] | None = None) -> TrackRun | None:
        """Start a run on the selected points (or point_ids). Returns the run, or None.
        `frames` limits it to part of the playback range."""
        if self.busy:
            self.message("A tracking run is already going. Stop it first (Ctrl+.).")
            return None
        cam = self.camera()
        if cam is None or self.plate_size() is None:
            self.message("Tracking needs a camera with footage.")
            return None
        ids = point_ids if point_ids is not None else [p.id for p in self.selected_points()]
        if not ids:
            self.message("Select the points to track.")
            return None
        first, last = frames if frames is not None else self.frame_range()
        kind = TrackRun
        if self.new_tracker and last - first > 1:
            from rexjaw.core.track.sure_run import SureRun as kind
        run = kind.prepare(self.project, cam.id, ids, direction, self.frame, first, last)
        mt = getattr(self.window, "manual_tracking", None)
        run.neighbors = mt is not None and getattr(mt.o, "extrapolate", "current") == "neighbors"
        if run.point_count == 0:
            self.message("Nothing to track. " + "; ".join(run.skipped[:4]))
            return None
        source = PlateSource(self.window.plates, cam, self.display_lut(cam))
        self.run = run
        self._cancel = threading.Event()
        self._error = None
        self.live = {}
        self._t0 = time.perf_counter()

        def work():
            try:
                run.execute(source, self.progress.emit, self._cancel)
            except Exception as exc:  # reported on the UI thread
                self._error = exc
            finally:
                self.progress.emit({"finished": True})

        self._thread = threading.Thread(target=work, name="rexjaw-track", daemon=True)
        self.run_started.emit(run)
        self._thread.start()
        log.info("%s started", run.label)
        return run

    def track_selected(self) -> None:
        """The Track button: run the selected points in the chosen direction, or
        in the points' own Direction (Attribute Editor) when they set one."""
        from rexjaw.core.track.data import point_overrides

        own = {point_overrides(self.project, p.id).get("direction") for p in self.selected_points()} - {None}
        self.track(own.pop() if len(own) == 1 else self.direction)

    def track_one(self, delta: int) -> None:
        """Track the selected points a single frame forward (1) or back (-1)."""
        first, last = self.frame_range()
        target = self.frame + delta
        if first <= target <= last:
            self.track("forward" if delta > 0 else "backward",
                       frames=(min(self.frame, target), max(self.frame, target)))

    def flip_direction(self) -> None:
        self.set_direction("backward" if self.direction == "forward" else "forward")
        self.message(f"Tracking direction: {DIRECTIONS[self.direction]}")

    def set_center_2d(self, on: bool) -> None:
        self.center_2d = bool(on)
        self.center_view()

    def center_view(self, *_a) -> None:
        """Center 2D: keep the selected point in the middle of the 2D view."""
        hook = getattr(self, "center_hook", None)     # the Manual Tracking window: Center 3D / Box
        if hook is not None and hook():
            return
        if not self.center_2d:
            return
        p = self.current_point()
        t = p.tracks.get(self.camera_id) if p is not None else None
        live = self.live.get(p.id) if p is not None else None
        xy = live[0] if live is not None and self.live_frame == self.frame else (
            t.at(self.frame) if t is not None else None)
        if xy is None:
            return
        vp = self.window.viewport
        x, y = vp.plate_to_view(np.array([xy], np.float64))[0]
        if (vp.xf.cx, vp.xf.cy) != (float(x), float(y)):
            vp.xf.cx, vp.xf.cy = float(x), float(y)
            vp.view_changed.emit()
            vp.update()

    def set_direction(self, direction: str) -> None:
        if direction in DIRECTIONS and direction != self.direction:
            self.direction = direction
            self.state_changed.emit()

    def _curve_span(self):
        """(points with a curve on this camera, first frame, last frame) of the selection."""
        cam = self.camera()
        pts = [p for p in self.selected_points() if cam is not None and cam.id in p.tracks
               and len(p.tracks[cam.id].frames)]
        if not pts:
            self.message("Select the points whose curves to delete.")
            return [], 0, 0
        return (pts, min(int(p.tracks[cam.id].frames[0]) for p in pts),
                max(int(p.tracks[cam.id].frames[-1]) for p in pts))

    def cut(self, before: bool) -> None:
        """Delete the selected points' curves before or after the current frame."""
        pts, lo, hi = self._curve_span()
        first, last = (lo, self.frame - 1) if before else (self.frame + 1, hi)
        if pts and first <= last:
            self.delete_range(first, last)

    def delete_curves(self) -> None:
        """Delete the selected points' whole 2D curves on this camera."""
        pts, lo, hi = self._curve_span()
        if pts:
            self.delete_range(lo, hi)

    def step_key(self, delta: int) -> None:
        """Go to the next or previous key frame of the selected points."""
        cam = self.camera()
        frames = sorted({int(f) for p in self.selected_points() if cam is not None and cam.id in p.tracks
                         for f in p.tracks[cam.id].frames[p.tracks[cam.id].keyed]})
        side = [f for f in frames if (f > self.frame if delta > 0 else f < self.frame)]
        if side:
            self.window.playback.seek(side[0] if delta > 0 else side[-1])

    def set_hidden(self, hidden: bool, points=None) -> None:
        pts = list(points if points is not None else self.selected_points())
        if pts:
            self.batch("Hide points" if hidden else "Show points",
                       D.set_point_settings_cmds(self.project, [p.id for p in pts], hidden=hidden))

    def show_hidden(self) -> None:
        pts = [p for p in self.project.points() if D.is_hidden(self.project, p.id)]
        if not pts:
            self.message("Unhide All Points: no hidden points.")
            return
        self.set_hidden(False, pts)
        self.message(f"Unhid {len(pts)} point(s)")

    def stop(self) -> None:
        if self.busy:
            self._cancel.set()
            self.message("Stopping the tracking run...")

    def _on_progress(self, info: dict) -> None:
        if info.get("finished"):
            self._finish()
            return
        self.live = info.get("points", {})
        self.live_frame = info.get("frame")
        if self.follow and self.live_frame is not None:
            self.window.playback.seek(self.live_frame)
        self.window.viewport.update()
        self.state_changed.emit()

    def _finish(self) -> None:
        if self._thread is not None:
            self._thread.join()
        self._thread = None
        run, self.run = self.run, None
        self.live, self.live_frame = {}, None
        if run is None:
            return
        if self._error is not None:
            log.error("Tracking failed: %s", self._error)
            self.message(f"Tracking failed: {self._error}")
        else:
            self.batch(run.label, run.commands(self.project))
            dt = time.perf_counter() - self._t0
            self.last_summary = run.summary()
            log.info("%s (%.1f s)", self.last_summary, dt)
            self.message(self.last_summary, 10000)
        self.run_finished.emit(run)
        self.state_changed.emit()
        self.window.viewport.update()

    def wait(self, timeout: float = 600.0) -> bool:
        """Block until the current run is committed (scripts and tests)."""
        end = time.monotonic() + timeout
        while self.run is not None and time.monotonic() < end:
            QApplication.processEvents()
            if self._thread is not None:
                self._thread.join(0.01)
        QApplication.processEvents()
        return self.run is None

    # ----------------------------------------------------- frame editing

    def place(self, x: float, y: float, new_point: bool = False) -> Point | None:
        """Key the current point at (x, y) on this frame, or add a new point there."""
        cam = self.camera()
        if cam is None:
            return None
        p = None if new_point else self.current_point()
        s = self.session
        if p is None:
            group = self.target_group()
            cmds = []
            if group is None:
                group = PointGroup(kind="camera", name=self.project.tde_name("group"),
                                   camera_id=cam.id)
                cmds.append(AddNode(group))
            p = Point(name=self.project.next_point_name(group))
            cmds.append(AddNode(p, group.id))
            cmds += D.set_key_cmds(self.project, p, cam.id, self.frame, (x, y))
            self.batch(f"Add point {p.name}", cmds)
            self.select([p.id])
            self.point_placed(p)
            return p
        if D.is_locked(p):
            self.message(f"{p.name} is locked")
            return p
        cmds = D.set_key_cmds(self.project, p, cam.id, self.frame, (x, y))
        if self.manual_mode:
            t = None
            for c in cmds:
                if getattr(c, "track", None) is not None:
                    t = c.track
            if t is not None:
                filled = D.interpolate_keys(t)
                q = D.merge_curve(D.quality_curve(p, cam.id), [self.frame], [1.0])
                cmds = D.track_edit_cmds(self.project, p, cam.id, filled, q, "Key point")
        s.batch("Key point", cmds)
        self.point_placed(p)
        return p

    def point_placed(self, p: Point) -> None:
        """A point was put down by hand: Gauge Markers Automatically snaps it."""
        mt = getattr(self.window, "manual_tracking", None)
        if mt is not None:
            mt.auto_gauge(p)

    def toggle_key(self) -> None:
        cam = self.camera()
        if cam:
            self.batch("Toggle key", [c for p in self.editable(self.selected_points())
                                      for c in D.toggle_key_cmds(self.project, p, cam.id, self.frame)])

    def delete_key(self) -> None:
        """Turn the key frame at the current frame back into an ordinary tracked frame."""
        cam = self.camera()
        if cam is None:
            return
        pts = []
        for p in self.editable(self.selected_points()):
            t = p.tracks.get(cam.id)
            if t is not None and bool(t.keyed[t.frames == self.frame].any()):
                pts.append(p)
        if not pts:
            self.message(f"Remove Keyframe: no keyframe at frame {self.frame} on the selected points"
                         " (key frames: Key- / Key+).")
            return
        cmds = []
        for p in pts:
            if self.frame in D.endframes(self.project, p.id, cam.id):     # an endframe is a key too
                cmds += D.toggle_endframe_cmds(self.project, p, cam.id, self.frame, unkey=True)[0]
            else:
                cmds += D.toggle_key_cmds(self.project, p, cam.id, self.frame)
        self.batch("Delete key", cmds)
        self.message(f"Removed keyframe at frame {self.frame}")

    def toggle_valid(self, frames=None, valid=None) -> None:
        cam = self.camera()
        if cam:
            frames = [self.frame] if frames is None else frames
            self.batch("Toggle valid", [c for p in self.editable(self.selected_points())
                                        for c in D.set_valid_cmds(self.project, p, cam.id, frames, valid)])

    def end_here(self) -> None:
        """End Point (3DE): the selected points' curves end on this frame (an
        "endframe": keyed here, switched off after it up to their next key,
        and tracking runs stop here); on an endframe it undoes that."""
        from rexjaw.ui.extensions.track_overlay import held_at, splined_at

        cam = self.camera()
        if cam is None:
            return
        pts = self.editable(self.selected_points())
        if not pts:
            self.message("End Point: select the points to end on this frame.")
            return
        cmds, done, none = [], {"set": [], "removed": []}, []
        for p in pts:
            t = p.tracks.get(cam.id)
            xy = None if t is None else (splined_at(t, self.frame) or held_at(t, self.frame))
            c, what = D.toggle_endframe_cmds(self.project, p, cam.id, self.frame, xy)
            cmds += c
            (done[what] if what else none).append(p.name)
        if cmds:
            self.batch("Toggle endframe", cmds)
        parts = []
        if done["set"]:
            parts.append(f"{', '.join(done['set'][:4])} end{'s' if len(done['set']) == 1 else ''} at frame {self.frame}")
        if done["removed"]:
            parts.append(f"endframe {self.frame} removed from {', '.join(done['removed'][:4])}")
        if none:
            parts.append(f"{', '.join(none[:4])}: no position to end on")
        self.message("End Point: " + "; ".join(parts))

    def delete_frame(self) -> None:
        self.delete_range(self.frame, self.frame)

    def delete_range(self, first: int, last: int, keys_too: bool = True, points=None) -> None:
        cam = self.camera()
        if cam:
            pts = self.editable(points if points is not None else self.selected_points())
            self.batch("Delete track frames", [c for p in pts for c in
                                               D.delete_range_cmds(self.project, p, cam.id, first, last, keys_too)])

    def interpolate(self, points=None) -> None:
        cam = self.camera()
        if not cam:
            return
        cmds = []
        for p in self.editable(points if points is not None else self.selected_points()):
            t = p.tracks.get(cam.id)
            if t is not None:
                cmds += D.track_edit_cmds(self.project, p, cam.id, D.interpolate_keys(t),
                                          D.quality_curve(p, cam.id), "Interpolate")
        self.batch("Interpolate between keys", cmds)

    def set_settings(self, points, **values) -> None:
        pts = list(points)
        if not pts:
            self.session.run(D.set_default_settings_cmd(self.project, **values))
            return
        cmds = D.set_point_settings_cmds(self.project, [p.id for p in pts], **values)
        if "fade_in" in values or "fade_out" in values:
            for p in pts:   # re-bake the weight curves in the same undo step
                st = D.settings_for(self.project, p.id)
                cmds += D.weight_cmds(p, int(values.get("fade_in", st.fade_in)),
                                      int(values.get("fade_out", st.fade_out)))
        self.batch("Tracking settings", cmds)

    def step_point(self, delta: int) -> None:
        pts = [p for p in self.project.points() if not D.is_hidden(self.project, p.id)]
        if not pts:
            return
        cur = self.current_point()
        i = next((k for k, p in enumerate(pts) if cur is not None and p.id == cur.id), -1)
        i = (i + delta) % len(pts) if i >= 0 else 0
        self.select([pts[i].id])


def install(window):
    from rexjaw.ui.extensions.track_overlay import TrackOverlay
    from rexjaw.ui.extensions.track_panels import install_panels
    from rexjaw.ui.extensions.track_tools import MaskTool, PointTool

    ctl = TrackController(window)
    window.track = ctl
    ctl.point_tool = PointTool(ctl)
    ctl.mask_tool = MaskTool(ctl)
    ctl.overlay = TrackOverlay(ctl)
    vp = window.viewport
    vp.overlays.append(ctl.overlay.draw)
    if vp.tool is None:
        vp.set_tool(ctl.point_tool)

    reg = window.reg
    m = window.track_menu

    def add(aid, text, slot, key="", checkable=False):
        act = reg.add(aid, text, slot, default=key)
        act.setCheckable(checkable)
        return act

    a = {}
    a["run"] = add("track.run", "&Track Selected Points", ctl.track_selected, "T")
    m.addAction(a["run"])
    a["fwd"] = add("track.forward", "Track &Forwards", lambda: ctl.track("forward"))
    a["bwd"] = add("track.backward", "Track &Backwards", lambda: ctl.track("backward"), "Shift+T")
    a["both"] = add("track.both", "Track Both Ways (Blend)", lambda: ctl.track("both"), "Ctrl+T")
    a["stop"] = add("track.stop", "&Stop Tracking", ctl.stop, "Ctrl+.")
    a["one_fwd"] = add("track.one_forward", "Track One Frame Forward", lambda: ctl.track_one(1), "Q")
    a["one_bwd"] = add("track.one_back", "Track One Frame Back", lambda: ctl.track_one(-1), "W")
    a["flip"] = add("track.flip_direction", "Flip Track Direction", ctl.flip_direction, "R")
    a["new"] = add("track.new_tracker", "New Tracker (Blur and Fast Pans)",
                   lambda: setattr(ctl, "new_tracker", a["new"].isChecked()), "", True)
    a["new"].setToolTip("Finds points through motion blur and whip pans, and cuts a track where it slipped.\n"
                        "Off: the classic tracker.")
    a["new"].setChecked(ctl.new_tracker)
    for k in ("fwd", "bwd", "both", "stop", "one_fwd", "one_bwd", "flip", "new"):
        m.addAction(a[k])
    m.addSeparator()

    def use_point_tool():
        vp.set_tool(ctl.point_tool)
        a["mask"].setChecked(False)

    def toggle_mask_tool():
        if a["mask"].isChecked():
            vp.set_tool(ctl.mask_tool)
        else:
            ctl.mask_tool.cancel()
            vp.set_tool(ctl.point_tool)

    def toggle_manual():
        ctl.manual_mode = a["manual"].isChecked()
        ctl.message("Manual keyframe mode: click places a key and steps a frame" if ctl.manual_mode
                    else "Manual keyframe mode off")
        ctl.state_changed.emit()

    a["tool"] = add("track.point_tool", "Point Tool", use_point_tool, "Ctrl+Shift+T")
    a["mask"] = add("track.mask_tool", "Occlusion Mask Tool", toggle_mask_tool, "M", True)
    a["manual"] = add("track.manual_mode", "Manual Keyframe Mode", toggle_manual, "Shift+K", True)
    for k in ("tool", "mask", "manual"):
        m.addAction(a[k])
    m.addSeparator()
    a["key"] = add("track.toggle_key", "Toggle Key at Frame", ctl.toggle_key, "K")
    a["valid"] = add("track.toggle_valid", "Toggle Valid at Frame", lambda: ctl.toggle_valid(), "Shift+E")
    a["end"] = add("track.end_here", "End Point", ctl.end_here, "E")
    a["del"] = add("track.delete_frame", "Delete Position at Frame", ctl.delete_frame, "Ctrl+D")
    a["delkey"] = add("track.delete_key", "Delete Key Frame", ctl.delete_key, "D")
    a["interp"] = add("track.interpolate", "Interpolate Between Keys", ctl.interpolate)
    for k in ("key", "delkey", "valid", "end", "del", "interp"):
        m.addAction(a[k])
    m.addSeparator()
    a["prev"] = add("track.prev_point", "Previous Point", lambda: ctl.step_point(-1), "Up")
    a["next"] = add("track.next_point", "Next Point", lambda: ctl.step_point(1), "Down")
    m.addAction(a["prev"])
    m.addAction(a["next"])
    m.addSeparator()
    a["hide"] = add("track.hide", "Hide From Display Area", lambda: ctl.set_hidden(True))
    a["show"] = add("track.show_hidden", "Show All Hidden Points", ctl.show_hidden)
    a["pkey"] = add("track.prev_key", "Previous Key Frame", lambda: ctl.step_key(-1), "PgUp")
    a["nkey"] = add("track.next_key", "Next Key Frame", lambda: ctl.step_key(1), "PgDown")
    for k in ("hide", "show", "pkey", "nkey"):
        m.addAction(a[k])
    em = window.edit_menu.addMenu("Delete Curve")
    a["cut_all"] = add("track.delete_curve", "Entirely", ctl.delete_curves)
    a["cut_after"] = add("track.cut_after", "Until End", lambda: ctl.cut(False), "Ctrl+E")
    a["cut_before"] = add("track.cut_before", "From Beginning", lambda: ctl.cut(True), "Ctrl+B")
    for k in ("cut_all", "cut_after", "cut_before"):
        em.addAction(a[k])
    m.addSeparator()
    m.addAction(add("track.frame_prev", "One Frame Back", lambda: window.playback.step(-1), ","))
    m.addAction(add("track.frame_next", "One Frame Forward", lambda: window.playback.step(1), "."))
    a["center"] = add("track.center_2d", "Center 2D", lambda: ctl.set_center_2d(a["center"].isChecked()), "Y", True)
    window.view_menu.addAction(a["center"])
    for aid, key in (("track.prev_key", "A"), ("track.next_key", "S")):
        m.addAction(reg.alias(aid, key))
    ctl.actions = a
    ctl.field_keys = FieldKeys(window)
    install_panels(window, ctl)
    return ctl
