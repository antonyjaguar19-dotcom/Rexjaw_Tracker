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

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QApplication

from rexjaw.core.commands import AddNode
from rexjaw.core.scene import Camera, Point, PointGroup
from rexjaw.core.track import data as D
from rexjaw.core.track.engine import PlateSource, TrackRun

log = logging.getLogger("rexjaw.track")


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
        self.follow = True              # move the playhead with the run
        self.manual_mode = False
        self.show_names = True
        self.show_trails = True
        self.trail_frames = 12
        self.show_all_boxes = False
        self.last_summary = ""
        self.progress.connect(self._on_progress)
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
        if colors is None:
            return None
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

    def track(self, direction: str, point_ids: list[str] | None = None) -> TrackRun | None:
        """Start a run on the selected points (or point_ids). Returns the run, or None."""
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
        first, last = self.frame_range()
        run = TrackRun.prepare(self.project, cam.id, ids, direction, self.frame, first, last)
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
                group = PointGroup(kind="camera", name=self.project.unique_name("group", "Camera Group"),
                                   camera_id=cam.id)
                cmds.append(AddNode(group))
            p = Point(name=self.project.unique_name("point", "Point"))
            cmds.append(AddNode(p, group.id))
            cmds += D.set_key_cmds(self.project, p, cam.id, self.frame, (x, y))
            self.batch(f"Add point {p.name}", cmds)
            self.select([p.id])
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
        return p

    def toggle_key(self) -> None:
        cam = self.camera()
        if cam:
            self.batch("Toggle key", [c for p in self.editable(self.selected_points())
                                      for c in D.toggle_key_cmds(self.project, p, cam.id, self.frame)])

    def toggle_valid(self, frames=None, valid=None) -> None:
        cam = self.camera()
        if cam:
            frames = [self.frame] if frames is None else frames
            self.batch("Toggle valid", [c for p in self.editable(self.selected_points())
                                        for c in D.set_valid_cmds(self.project, p, cam.id, frames, valid)])

    def end_here(self) -> None:
        cam = self.camera()
        if cam:
            self.batch("End track", [c for p in self.editable(self.selected_points())
                                     for c in D.end_track_cmds(self.project, p, cam.id, self.frame)])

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
    a["fwd"] = add("track.forward", "Track &Forwards", lambda: ctl.track("forward"), "T")
    a["bwd"] = add("track.backward", "Track &Backwards", lambda: ctl.track("backward"), "Shift+T")
    a["both"] = add("track.both", "Track Both Ways (Blend)", lambda: ctl.track("both"), "Ctrl+T")
    a["stop"] = add("track.stop", "&Stop Tracking", ctl.stop, "Ctrl+.")
    for k in ("fwd", "bwd", "both", "stop"):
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
    a["valid"] = add("track.toggle_valid", "Toggle Valid at Frame", lambda: ctl.toggle_valid(), "E")
    a["end"] = add("track.end_here", "End Track Here", ctl.end_here, "Shift+E")
    a["del"] = add("track.delete_frame", "Delete Position at Frame", ctl.delete_frame, "Ctrl+D")
    a["interp"] = add("track.interpolate", "Interpolate Between Keys", ctl.interpolate)
    for k in ("key", "valid", "end", "del", "interp"):
        m.addAction(a[k])
    m.addSeparator()
    a["prev"] = add("track.prev_point", "Previous Point", lambda: ctl.step_point(-1), "[")
    a["next"] = add("track.next_point", "Next Point", lambda: ctl.step_point(1), "]")
    m.addAction(a["prev"])
    m.addAction(a["next"])
    ctl.actions = a
    install_panels(window, ctl)
    return ctl
