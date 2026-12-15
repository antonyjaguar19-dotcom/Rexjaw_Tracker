"""Footage panel: the active camera's image sequence, colour and cache."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.color import ColorManager
from rexjaw.core.footage import detect
from rexjaw.core.plates import PlateManager
from rexjaw.core.scene import Camera
from rexjaw.ui import theme
from rexjaw.ui.fields import Typed

log = logging.getLogger("rexjaw.ui")

_FILTER = "Images (*.exr *.jpg *.jpeg *.png);;All files (*)"


class FootagePanel(QWidget):
    display_changed = Signal(str, str)   # display, view
    cache_whole_range = Signal()
    cache_cleared = Signal()

    def __init__(self, session: Session, plates: PlateManager, colors: ColorManager | None, parent=None):
        super().__init__(parent)
        self.session = session
        self.plates = plates
        self.colors = colors
        self.camera_id = ""
        self._updating = False
        self._cache_state = (0, 0, 0, 0)   # cached, frames in range, frames that fit, unreadable
        # set by the main window: creates a camera when none exists, returns its id
        self.ensure_camera: "Callable[[], str] | None" = None

        self.cam_label = QLabel("No camera")
        self.cam_label.setStyleSheet("font-weight: 600;")
        self.cam_label.setWordWrap(True)
        self.path = QLineEdit()
        self.path.setPlaceholderText("Pick any frame, or type a pattern like plate.####.exr")
        self._path = Typed(self.path)
        self.path.editingFinished.connect(self._path_finished)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)

        self.l_pattern = QLabel("-")
        self.l_range = QLabel("-")
        self.l_missing = QLabel("-")
        self.l_res = QLabel("-")
        self.l_format = QLabel("-")
        for l in (self.l_pattern, self.l_missing):
            l.setWordWrap(True)
        self.layer = QComboBox()
        self.layer.activated.connect(lambda _i: self._set("layer", self.layer.currentData() or ""))
        self.space = QComboBox()
        self.space.activated.connect(lambda _i: self._set("input_colorspace", self.space.currentText()))

        seq_box = QGroupBox("Sequence")
        f = QFormLayout(seq_box)
        f.addRow("Pattern", self.l_pattern)
        f.addRow("Frames", self.l_range)
        f.addRow("Missing", self.l_missing)
        f.addRow("Resolution", self.l_res)
        f.addRow("Format", self.l_format)
        f.addRow("Layer", self.layer)
        f.addRow("Colour space", self.space)

        self.display = QComboBox()
        self.view = QComboBox()
        self.display.activated.connect(self._display_picked)
        self.view.activated.connect(lambda _i: self.display_changed.emit(self.display.currentText(),
                                                                         self.view.currentText()))
        # OCIO names can be long: let the combos shrink with the dock (QA m6);
        # the drop-down list still shows the full names.
        for c in (self.layer, self.space, self.display, self.view):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(14)
        view_box = QGroupBox("Viewing (all cameras)")
        fv = QFormLayout(view_box)
        fv.addRow("Display", self.display)
        fv.addRow("View", self.view)

        self.cache_bar = QProgressBar()
        self.cache_bar.setTextVisible(True)
        self.cache_note = QLabel("")
        self.cache_note.setWordWrap(True)
        self.cache_note.setStyleSheet(theme.NOTE_STYLE)
        self.cache_note.hide()
        b_fill = QPushButton("Cache range")
        b_fill.clicked.connect(self.cache_whole_range.emit)
        b_clear = QPushButton("Clear cache")
        b_clear.clicked.connect(self._clear_cache)
        cache_box = QGroupBox("Frame cache")
        cl = QVBoxLayout(cache_box)
        cl.addWidget(self.cache_bar)
        cl.addWidget(self.cache_note)
        cr = QHBoxLayout()
        cr.addWidget(b_fill)
        cr.addWidget(b_clear)
        cl.addLayout(cr)

        lay = QVBoxLayout(self)
        lay.addWidget(self.cam_label)
        lay.addLayout(row)
        lay.addWidget(seq_box)
        lay.addWidget(view_box)
        lay.addWidget(cache_box)
        lay.addStretch(1)

        if colors is not None:
            self.space.addItems(colors.colorspaces())
            self.display.addItems(colors.displays())
        session.subscribe(self.refresh)

    # --------------------------------------------------------------- binding

    def camera(self) -> Camera | None:
        node = self.session.project.try_find(self.camera_id) if self.camera_id else None
        return node if isinstance(node, Camera) else None

    def set_camera(self, camera_id: str) -> None:
        self.camera_id = camera_id
        self.refresh()

    def set_display_view(self, display: str, view: str) -> None:
        self.display.setCurrentText(display)
        self._fill_views()
        self.view.setCurrentText(view)

    def _fill_views(self) -> None:
        if self.colors is None:
            return
        cur = self.view.currentText()
        self.view.clear()
        self.view.addItems(self.colors.views(self.display.currentText()))
        if cur:
            self.view.setCurrentText(cur)

    def _display_picked(self, _i: int) -> None:
        self._fill_views()
        if self.colors is not None:
            self.view.setCurrentText(self.colors.default_view(self.display.currentText()))
        self.display_changed.emit(self.display.currentText(), self.view.currentText())

    def refresh(self) -> None:
        cam = self.camera()
        # Stay enabled with no camera: Browse then creates one.
        for w in (self.layer, self.space):
            w.setEnabled(cam is not None)
        if cam is None:
            self.cam_label.setText("No camera yet - Browse creates one")
            self._path.show_text("", "")
            return
        self.cam_label.setText(cam.name)
        self._path.show_text(cam.footage, cam.id)
        pi = self.plates.plate(cam.footage)
        self.layer.clear()
        if pi is None:
            for l in (self.l_pattern, self.l_range, self.l_missing, self.l_res, self.l_format):
                l.setText("-")
            if cam.footage:
                self.l_pattern.setText(f"Not found: {Path(cam.footage).name}")
                self.l_pattern.setToolTip(cam.footage)
        else:
            seq, info = pi.sequence, pi.info
            self.l_pattern.setText(Path(seq.pattern).name)
            self.l_pattern.setToolTip(seq.pattern)
            self.l_range.setText("still image" if seq.is_still else f"{seq.first} - {seq.last} ({len(seq.frames)} files)")
            miss = seq.missing()
            if not miss:
                self.l_missing.setText("none")
                self.l_missing.setStyleSheet("")
            else:
                head = ", ".join(str(m) for m in miss[:12])
                self.l_missing.setText(f"{len(miss)}: {head}{' ...' if len(miss) > 12 else ''}")
                self.l_missing.setStyleSheet(theme.NOTE_STYLE)
            dw = info.data_window
            extra = "" if dw == info.display_window else f"  (data window {dw[2]}x{dw[3]} at {dw[0]},{dw[1]})"
            self.l_res.setText(f"{info.width} x {info.height}{extra}")
            self.l_format.setText(info.format)
            for lyr in info.layers:
                self.layer.addItem(lyr.label, lyr.id)
            i = self.layer.findData(cam.layer)
            self.layer.setCurrentIndex(max(0, i))
        if cam.input_colorspace:
            self.space.setCurrentText(cam.input_colorspace)
        self.refresh_cache()

    def refresh_cache(self) -> None:
        bufs = self.plates.buffers if self.plates.buffering() else None
        used = self.plates.cache.bytes_used / (1024 * 1024)
        limit = self.plates.cache.max_bytes / (1024 * 1024)
        if bufs is not None:
            used += bufs.bytes_used / (1024 * 1024)
            limit = bufs.max_bytes / (1024 * 1024)
        cached, total, fits, bad = self._cache_state
        # Progress is counted in frames: a bar of memory used never filled up on
        # a short plate, so a finished cache looked stuck.
        self.cache_bar.setRange(0, max(1, total))
        self.cache_bar.setValue(min(cached, total))
        done = total > 0 and cached >= total
        self.cache_bar.setFormat(f"{cached} of {total} frames{' - complete' if done else ''}  ({used:,.0f} MB)")
        self.cache_bar.setToolTip(f"Memory used: {used:,.0f} of {limit:,.0f} MB")
        notes = []
        if bufs is not None:
            self.cache_bar.setToolTip(f"Image buffers (decoded once, 8 bit, compressed): "
                                      f"{bufs.bytes_used / 2 ** 20:,.0f} of {limit:,.0f} MB; decoded frames "
                                      f"around the playhead: {self.plates.cache.bytes_used / 2 ** 20:,.0f} MB")
        if total > fits > 0 and bufs is not None:
            notes.append(f"Only {fits} of {total} frames fit in the image buffers ({limit:,.0f} MB). Playback > Export "
                         f"Buffer Compression File buffers them all on disk, so none is decoded again; or raise "
                         f"Image Cache Size, or turn on SSD mode, in Edit > Preferences.")
        elif total > fits > 0:
            notes.append(f"Only {fits} of {total} frames fit in {limit:,.0f} MB, so the frames around the "
                         f"current one are kept. Raise the cache size in Edit > Preferences, "
                         f"or set Proxy to Half or Quarter.")
        if bad:
            notes.append(f"{bad} frame{'s' if bad != 1 else ''} could not be read (see the Log).")
        self.cache_note.setText("\n".join(notes))
        self.cache_note.setVisible(bool(notes))

    def set_cache_state(self, cached: int, total: int, fits: int, unreadable: int) -> None:
        """Frames cached / in the playback range / that fit in memory / unreadable."""
        self._cache_state = (cached, total, fits, unreadable)
        self.refresh_cache()

    # ----------------------------------------------------------------- edits

    def browse(self) -> None:
        """Pick any frame of a sequence. Creates a camera first if there is none."""
        cam = self.camera()
        from rexjaw.ui.start_dirs import start as _start

        start = _start("images", str(Path(cam.footage).parent) if cam is not None and cam.footage else "")
        path, _ = QFileDialog.getOpenFileName(self.window(), "Pick any frame of the sequence", start, _FILTER)
        if path:
            self._set_footage(path)

    _browse = browse  # older name, kept for callers

    def _path_finished(self) -> None:
        if self._path.changed() and self._set_footage(self.path.text().strip()):
            self._path.settle()
            self.refresh()

    def _set_footage(self, path: str) -> bool:
        """Give the camera (made first if there is none) its footage; False when nothing was set."""
        cam = self.camera()
        if cam is None and self.ensure_camera is not None:
            self.camera_id = self.ensure_camera()
            cam = self.camera()
        if cam is None or not path or path == cam.footage:
            return False
        space = self.colors.default_input(path) if self.colors else ""
        try:
            # Forget what was read from this path BEFORE the camera shows it.
            # Doing it after cancelled the new plate's first loads.
            self.plates.forget(detect(path).pattern)
            seq = self.session.set_footage(cam.id, path, space)
        except (OSError, FileNotFoundError, ValueError) as exc:
            log.warning("Footage not found: %s", exc)
            self.refresh()
            return False
        log.info("%s: %s, frames %d-%d", cam.name, seq.pattern, seq.first, seq.last)
        return True

    def _set(self, attr: str, value: str) -> None:
        cam = self.camera()
        if cam is not None and getattr(cam, attr) != value:
            self.session.set_attr(cam.id, attr, value)

    def _clear_cache(self) -> None:
        self.cache_cleared.emit()
        self.plates.clear_buffers()
        self.refresh_cache()
        win = self.window()
        if hasattr(win, "statusBar"):
            win.statusBar().showMessage("Image buffers and render cache cleared", 4000)
