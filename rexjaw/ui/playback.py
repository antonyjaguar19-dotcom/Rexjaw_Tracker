"""Playback clock: real-time (drops frames to keep speed) or every frame (never skips)."""
from __future__ import annotations

from PySide6.QtCore import QElapsedTimer, QObject, Qt, QTimer, Signal


class PlaybackController(QObject):
    frame_changed = Signal(int)
    playing_changed = Signal(bool)
    range_changed = Signal(int, int)
    fps_measured = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.first = 1
        self.last = 100
        self.frame = 1
        self.fps = 24.0
        self.direction = 0          # 0 stopped, 1 forward, -1 backward
        self.loop = True
        self.swing = False
        self.frame_step = 1          # the camera's Step (Attribute Editor): frames per step
        self.realtime = True
        self.speed = 1.0             # fraction of camera fps (<= 0 means Fullspeed)
        self.preroll_seconds = 1.0   # real time: decode this much ahead before the clock starts
        self.preroll_timeout = 3.0   # ...but never wait longer than this
        self.is_ready = lambda frame: True   # set by the owner: is this frame decoded?
        self._buffering = False
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._start_frame = 1
        self._shown = 0
        self._fps_clock = QElapsedTimer()
        self._due = 1000.0 / self.fps

    # --------------------------------------------------------------- control

    @property
    def playing(self) -> bool:
        return self.direction != 0

    def set_range(self, first: int, last: int) -> None:
        first, last = int(first), int(max(first, last))
        if (first, last) == (self.first, self.last):
            return
        self.first, self.last = first, last
        self.range_changed.emit(first, last)
        if not first <= self.frame <= last:
            self.seek(min(max(self.frame, first), last))

    def _period(self) -> float:
        return 0.0 if self.speed <= 0 else 1000.0 / max(0.1, self.fps * self.speed)

    def set_speed(self, speed: float) -> None:
        self.speed = float(speed)
        self.realtime = self.speed > 0
        if self.playing:
            self._start_frame = self.frame
            self._clock.restart()
            self._due = self._period()

    def seek(self, frame: int) -> None:
        frame = int(min(max(frame, self.first), self.last))
        if self.playing:
            self._start_frame = frame
            self._clock.restart()
            self._due = self._period()
        if frame != self.frame:
            self.frame = frame
            self.frame_changed.emit(frame)

    def step(self, delta: int) -> None:
        self.stop()
        f = self.frame + delta * max(1, int(self.frame_step))
        if self.swing:
            if f > self.last:
                f = max(self.first, 2 * self.last - f)
            elif f < self.first:
                f = min(self.last, 2 * self.first - f)
        else:
            if f > self.last:
                f = self.first if self.loop else self.last
            elif f < self.first:
                f = self.last if self.loop else self.first
        self.seek(f)

    def play(self, direction: int = 1) -> None:
        if direction == self.direction:
            return
        self.direction = 1 if direction >= 0 else -1
        self._start_frame = self.frame
        self._buffering = self.realtime and self.preroll_seconds > 0
        self._clock.start()
        self._fps_clock.start()
        self._shown = 0
        self._due = self._period()
        # tick well inside one frame: a tick every half frame drifts a 41.7 ms frame to 62 ms
        self._timer.start(max(1, int(250 / max(1.0, self.fps))))
        self.playing_changed.emit(True)

    def toggle(self, direction: int = 1) -> None:
        if self.playing:
            self.stop()
        else:
            self.play(direction)

    def stop(self) -> None:
        if not self.playing:
            return
        self.direction = 0
        self._timer.stop()
        self.playing_changed.emit(False)

    # ------------------------------------------------------------------ clock

    def _wrap(self, f: int) -> int | None:
        n = self.last - self.first + 1
        if self.first <= f <= self.last:
            return f
        if self.swing:
            if n <= 1:
                return self.first
            p = 2 * (n - 1)
            r = (f - self.first) % p
            return self.first + (r if r < n else p - r)
        if not self.loop:
            return None
        return self.first + (f - self.first) % n

    def _prerolled(self) -> bool:
        n = max(1, int(self.preroll_seconds * self.fps))
        f = self.frame
        for _ in range(n):
            nxt = self._wrap(f + self.direction)
            if nxt is None:
                break
            f = nxt
            if not self.is_ready(f):
                return False
        return True

    def _tick(self) -> None:
        if self._buffering:
            if self._prerolled() or self._clock.elapsed() >= self.preroll_timeout * 1000:
                self._buffering = False
                self._start_frame = self.frame
                self._clock.restart()
                self._fps_clock.restart()
                self._due = self._period()
            return
        if self.realtime:
            elapsed = self._clock.elapsed() / 1000.0
            k = max(1, int(self.frame_step))
            eff_fps = self.fps * self.speed if self.speed > 0 else self.fps
            target = self._start_frame + self.direction * int(elapsed * eff_fps) * k
            wrapped = self._wrap(target)
            if wrapped is None:
                self.seek(self.last if self.direction > 0 else self.first)
                self.stop()
                return
            if self.swing and not (self.first <= target <= self.last):
                self.direction = -self.direction
                self._start_frame = wrapped
                self._clock.restart()
            if wrapped != self.frame and self.is_ready(wrapped):
                self._show(wrapped)
        else:
            # every frame: advance only when the next frame is decoded, at most at fps
            now = self._clock.elapsed()
            due = now >= self._due
            k = max(1, int(self.frame_step))
            raw = self.frame + self.direction * k
            nxt = self._wrap(raw)
            if nxt is None:
                self.stop()
                return
            if due and self.is_ready(nxt):
                if self.swing and not (self.first <= raw <= self.last):
                    self.direction = -self.direction
                period = self._period()
                # keep the beat: the next frame is due one period after this one was due,
                # unless decoding fell behind (then count from now)
                self._due = (self._due + period if now - self._due < period else now + period) if period > 0 else 0.0
                self._show(nxt)

    def _show(self, f: int) -> None:
        self.frame = f
        self.frame_changed.emit(f)
        self._shown += 1
        ms = self._fps_clock.elapsed()
        if ms >= 1000:
            self.fps_measured.emit(self._shown * 1000.0 / ms)
            self._shown = 0
            self._fps_clock.restart()
