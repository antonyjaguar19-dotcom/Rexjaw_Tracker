"""Image <-> widget coordinate mapping for the 2D viewport. No Qt, so it is testable.

Image coordinates are full-resolution display-window pixels, origin top-left,
y down. A proxy texture is drawn over the same rectangle, so tracks and tools
always work in full-resolution pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

MIN_ZOOM, MAX_ZOOM = 1 / 64, 256.0


@dataclass
class ViewTransform:
    img_w: int = 1920
    img_h: int = 1080
    pixel_aspect: float = 1.0
    zoom: float = 1.0          # widget px per image px, vertically
    cx: float = 960.0          # image point at the widget centre
    cy: float = 540.0
    ww: int = 1                # widget size
    wh: int = 1

    @property
    def sx(self) -> float:
        return self.zoom * self.pixel_aspect

    @property
    def sy(self) -> float:
        return self.zoom

    def image_to_widget(self, x: float, y: float) -> tuple[float, float]:
        return self.ww / 2 + (x - self.cx) * self.sx, self.wh / 2 + (y - self.cy) * self.sy

    def widget_to_image(self, wx: float, wy: float) -> tuple[float, float]:
        return self.cx + (wx - self.ww / 2) / self.sx, self.cy + (wy - self.wh / 2) / self.sy

    def set_image(self, w: int, h: int, pixel_aspect: float = 1.0) -> bool:
        changed = (w, h, pixel_aspect) != (self.img_w, self.img_h, self.pixel_aspect)
        self.img_w, self.img_h, self.pixel_aspect = int(w), int(h), float(pixel_aspect)
        return changed

    def resize(self, ww: int, wh: int) -> None:
        self.ww, self.wh = max(1, int(ww)), max(1, int(wh))

    def fit(self, margin: float = 0.95) -> None:
        self.zoom = _clamp(min(self.ww / (self.img_w * self.pixel_aspect), self.wh / self.img_h) * margin)
        self.cx, self.cy = self.img_w / 2, self.img_h / 2

    def one_to_one(self) -> None:
        """One image pixel per screen pixel, keeping the view centre."""
        self.zoom = 1.0

    def zoom_about(self, wx: float, wy: float, factor: float) -> None:
        ix, iy = self.widget_to_image(wx, wy)
        self.zoom = _clamp(self.zoom * factor)
        # keep (ix, iy) under the cursor
        self.cx = ix - (wx - self.ww / 2) / self.sx
        self.cy = iy - (wy - self.wh / 2) / self.sy

    def pan(self, dx: float, dy: float) -> None:
        self.cx -= dx / self.sx
        self.cy -= dy / self.sy

    def image_rect_ndc(self) -> tuple[float, float, float, float]:
        """Left, top, right, bottom of the image in normalised device coordinates."""
        x0, y0 = self.image_to_widget(0, 0)
        x1, y1 = self.image_to_widget(self.img_w, self.img_h)
        to_x = lambda x: 2 * x / self.ww - 1  # noqa: E731
        to_y = lambda y: 1 - 2 * y / self.wh  # noqa: E731
        return to_x(x0), to_y(y0), to_x(x1), to_y(y1)


def _clamp(z: float) -> float:
    return max(MIN_ZOOM, min(MAX_ZOOM, z))
