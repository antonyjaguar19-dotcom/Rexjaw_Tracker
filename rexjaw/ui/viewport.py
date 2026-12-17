"""2D viewport: the plate on the GPU with colour management and image controls."""
from __future__ import annotations

import ctypes
import logging

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from rexjaw.core import image_controls as IC
from rexjaw.core.color import DisplayLUT
from rexjaw.ui.view_transform import ViewTransform

log = logging.getLogger("rexjaw.ui")

_VERT = """
#version 330 core
layout(location = 0) in vec2 pos;
layout(location = 1) in vec2 uv_in;
out vec2 uv;
void main() { uv = uv_in; gl_Position = vec4(pos, 0.0, 1.0); }
"""

_FRAG = """
#version 330 core
in vec2 uv;
out vec4 color;
uniform sampler2D plate;
uniform sampler3D lut;
uniform float lut_size;
uniform int shaper_log;
uniform vec2 shaper_range;
uniform vec2 texel;
uniform float exposure;
uniform float gamma;
uniform float contrast;
uniform float saturation;
uniform float sharpen;   // > 0 sharpens, < 0 blurs
uniform vec3 offset;     // red / green / blue offsets plus brightness
uniform vec2 curve_pts[16];
uniform int curve_n;     // 0: no curve
uniform int channel;   // 0 rgb, 1 red, 2 green, 3 blue, 4 alpha, 5 luma
uniform int invert;
uniform vec4 chroma[8];   // chroma key picks: rgb, sign (+1 / -1)
uniform int chroma_n;
uniform float chroma_tol;
uniform int chroma_invert;
uniform float chroma_contrast;
uniform sampler2D warp;   // optional: plate texture coords per view texel
uniform int use_warp;
uniform int passthru;     // 1: the plate texture is already display values (legacy rendering)

vec3 shape(vec3 c) {
    vec3 s;
    if (shaper_log == 1) {
        s = (log2(max(c, vec3(exp2(shaper_range.x)))) - shaper_range.x)
            / (shaper_range.y - shaper_range.x);
    } else {
        s = (c - shaper_range.x) / (shaper_range.y - shaper_range.x);
    }
    return clamp(s, 0.0, 1.0);
}

vec3 to_display(vec3 c) {
    vec3 s = shape(c);
    vec3 coord = s * ((lut_size - 1.0) / lut_size) + 0.5 / lut_size;
    return texture(lut, coord).rgb;
}

float tone(float v) {
    v = clamp(v, 0.0, 1.0);
    if (v <= curve_pts[0].x) return curve_pts[0].y;
    for (int i = 1; i < 16; ++i) {
        if (i >= curve_n) break;
        vec2 a = curve_pts[i - 1];
        vec2 b = curve_pts[i];
        if (v <= b.x) {
            float t = (b.x > a.x) ? (v - a.x) / (b.x - a.x) : 1.0;
            return mix(a.y, b.y, t);
        }
    }
    return curve_pts[curve_n - 1].y;
}

void main() {
    vec2 suv = uv;
    if (use_warp == 1) {
        suv = texture(warp, uv).rg;
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) {
            color = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }
    }
    vec4 p = texture(plate, suv);
    if (passthru == 1) {
        color = vec4(clamp(p.rgb, 0.0, 1.0), 1.0);
        return;
    }
    if (sharpen != 0.0) {
        vec3 n = texture(plate, suv + vec2(texel.x, 0.0)).rgb
               + texture(plate, suv - vec2(texel.x, 0.0)).rgb
               + texture(plate, suv + vec2(0.0, texel.y)).rgb
               + texture(plate, suv - vec2(0.0, texel.y)).rgb;
        if (sharpen > 0.0) p.rgb += sharpen * (4.0 * p.rgb - n);
        else p.rgb += -sharpen * ((p.rgb + n) / 5.0 - p.rgb);
    }
    vec3 c;
    if (channel == 4) {
        c = vec3(p.a);
    } else {
        c = to_display(p.rgb * exp2(exposure));
        c = (c - 0.5) * contrast + 0.5;
        float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = mix(vec3(y), c, saturation);
        c += offset;
        c = pow(max(c, vec3(0.0)), vec3(1.0 / gamma));
        if (curve_n >= 2) c = vec3(tone(c.r), tone(c.g), tone(c.b));
        if (channel == 1) c = vec3(c.r);
        else if (channel == 2) c = vec3(c.g);
        else if (channel == 3) c = vec3(c.b);
        else if (channel == 5) c = vec3(dot(c, vec3(0.2126, 0.7152, 0.0722)));
        if (chroma_n > 0) {
            vec3 k = clamp(c, 0.0, 1.0);
            float dp = 1e9;
            float dm = 1e9;
            for (int i = 0; i < 8; ++i) {
                if (i >= chroma_n) break;
                float d = distance(k, chroma[i].rgb);
                if (chroma[i].a > 0.0) dp = min(dp, d); else dm = min(dm, d);
            }
            float v = clamp(1.0 - dp / max(chroma_tol, 1e-4), 0.0, 1.0);
            if (dm < dp) v = 0.0;
            v = clamp((v - 0.5) * (1.0 + 9.0 * chroma_contrast) + 0.5, 0.0, 1.0);
            if (chroma_invert == 1) v = 1.0 - v;
            c = vec3(v);
        }
    }
    if (invert == 1) c = 1.0 - c;
    color = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

CHANNEL_INDEX = {"rgb": 0, "red": 1, "green": 2, "blue": 3, "alpha": 4, "luma": 5}
DEFAULT_CONTROLS = {
    **IC.NEUTRAL,
}


def restore_qt_gl_state(units: int = 4) -> None:
    """Put GL state back the way QPainter's GL engine expects it.

    Our drawing binds plate/LUT/warp textures on several units and sets the
    unpack alignment to 1. Qt's glyph cache uploads text images assuming the
    default alignment (4) and its own texture bindings, so leaving ours in
    place garbles every overlay label (QA M8). Call before endNativePainting().
    """
    try:
        for unit in range(units):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
        GL.glUseProgram(0)
    except Exception:  # no current context (offscreen tests)
        pass


MSAA_SAMPLES = 8        # smooth edges of everything drawn in the 2D and 3D views


def set_default_gl_format() -> None:
    """Call before creating the QApplication."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSwapInterval(1)
    fmt.setSamples(MSAA_SAMPLES)
    QSurfaceFormat.setDefaultFormat(fmt)


class Viewport2D(QOpenGLWidget):
    pixel_hover = Signal(float, float, object)  # image x, y, rgba tuple or None
    view_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "image")      # hotkeys of the Image View (rexjaw.ui.actions)
        self.setMinimumSize(320, 200)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.xf = ViewTransform()
        self._image: np.ndarray | None = None
        self._proxy = 1
        self._dirty_tex = False
        self._lut: DisplayLUT | None = None
        self._dirty_lut = False
        self.controls = dict(DEFAULT_CONTROLS)
        self.legacy = False
        self.frame = 0
        self.missing = False
        self.message = "No footage. Set a camera's footage in the Footage panel."
        self.show_safe_areas = False
        self.show_display_window = True
        self.roi: QRectF | None = None
        self._gl_ok = False
        self._fitted = False
        self._drag: tuple[str, float, float] | None = None
        self._prog = self._vao = self._vbo = 0
        self._tex = self._lut_tex = 0
        self._tex_size = (0, 0)
        self._uniforms: dict[str, int] = {}
        # Extension hooks. Overlays: fn(painter, view_transform, frame) drawn on
        # top of the plate in widget pixels. Tool: object with optional
        # press(e, ix, iy) / move(e, ix, iy) / release(e, ix, iy) /
        # double_click(e, ix, iy) / key(e) methods returning True when they
        # handled the event; navigation (wheel, middle/alt drags) always wins.
        self.overlays: list = []
        self.tool = None
        # Grabbers: objects asked first on every press (press(e, ix, iy) -> True
        # takes the drag), then sent move / release / cancel (Esc) until release.
        # The Lineup environment's camera / object moves (Shift + drag) use this.
        self.grabbers: list = []
        # Optional warp (the lens extension's undistorted view). When set, the
        # view shows a different image space: overlays and tools that work in
        # plate pixels map their points with plate_to_view / view_to_plate.
        self.warp = None            # float32 (h, w, 2) plate texture coords, or None
        self.warp_rect = (0.0, 0.0, 0.0, 0.0)
        self._warp_fwd = None
        self._warp_inv = None
        self._warp_tex = 0
        self._dirty_warp = False

    _fit_state = None    # view values as fit() left them

    def set_warp(self, warp, rect=None, plate_to_view=None, view_to_plate=None) -> None:
        """Show the plate through a warp map, or the plain plate with None.

        warp: float32 (h, w, 2) array of plate texture coordinates (x / W,
        y / H, top-down) at the texel centres of a texture covering `rect`
        (x0, y0, x1, y1 in view pixels). Texels outside 0..1 draw black.
        plate_to_view / view_to_plate: fn(xy (N, 2)) -> (N, 2) point mappings.
        """
        if warp is None:
            self.warp = None
            self._warp_fwd = self._warp_inv = None
        else:
            self.warp = np.ascontiguousarray(warp, np.float32)
            self.warp_rect = tuple(float(v) for v in (rect or (0, 0, self.xf.img_w, self.xf.img_h)))
            self._warp_fwd, self._warp_inv = plate_to_view, view_to_plate
        self._dirty_warp = self.warp is not None
        self.update()

    def plate_to_view(self, xy) -> np.ndarray:
        """Plate pixels -> pixels of the image being shown (identity unless warped)."""
        xy = np.asarray(xy, np.float64)
        return xy if self.warp is None or self._warp_fwd is None else np.asarray(self._warp_fwd(xy))

    def view_to_plate(self, xy) -> np.ndarray:
        xy = np.asarray(xy, np.float64)
        return xy if self.warp is None or self._warp_inv is None else np.asarray(self._warp_inv(xy))

    def set_tool(self, tool) -> None:
        self.tool = tool
        self.update()

    def _tool_call(self, name: str, e, *args) -> bool:
        fn = getattr(self.tool, name, None) if self.tool is not None else None
        try:
            return bool(fn(e, *args)) if fn is not None else False
        except Exception:
            log.exception("Viewport tool %s failed", name)
            return False

    # ------------------------------------------------------------- public API

    def set_plate_size(self, w: int, h: int, pixel_aspect: float = 1.0) -> None:
        if self.xf.set_image(w, h, pixel_aspect) or not self._fitted:
            self.xf.resize(self.width(), self.height())
            self.xf.fit()
            self._remember_fit()
            self._fitted = True
        self.update()

    def set_image(self, img: np.ndarray | None, frame: int, proxy: int = 1, missing: bool = False) -> None:
        self._image = img
        self._proxy = proxy
        self.frame = frame
        self.missing = missing
        self._dirty_tex = img is not None
        self.update()

    def set_lut(self, lut: DisplayLUT | None) -> None:
        self._lut = lut
        self._dirty_lut = True
        self.update()

    def set_controls(self, controls: dict) -> None:
        self.controls = IC.effective({**DEFAULT_CONTROLS, **controls})
        if self.legacy and self._image is not None:
            self._dirty_tex = True
        self.update()

    def set_legacy(self, on: bool) -> None:
        """Preferences: Use Legacy OpenGL Image Rendering - the image controls and
        display transform run on the CPU; the GPU only shows the result."""
        if bool(on) != self.legacy:
            self.legacy = bool(on)
            self._dirty_tex = self._image is not None
            self.update()

    def fit(self) -> None:
        self.xf.resize(self.width(), self.height())
        self.xf.fit()
        self._remember_fit()
        self.view_changed.emit()
        self.update()

    def one_to_one(self) -> None:
        self.xf.one_to_one()
        self.view_changed.emit()
        self.update()

    def sample(self, x: float, y: float) -> tuple[float, ...] | None:
        """Source pixel value at full-resolution image coords (from the shown proxy)."""
        img = self._image
        if img is None:
            return None
        if self.warp is not None:
            x, y = self.view_to_plate([[x, y]])[0]
            if not (np.isfinite(x) and np.isfinite(y)):
                return None
        px, py = int(x // self._proxy), int(y // self._proxy)
        if 0 <= py < img.shape[0] and 0 <= px < img.shape[1]:
            return tuple(float(v) for v in img[py, px])
        return None

    # --------------------------------------------------------------------- GL

    def initializeGL(self) -> None:
        try:
            self._init_gl()
            self._gl_ok = True
        except Exception as exc:  # no usable OpenGL 3.3
            self._gl_ok = False
            self.message = f"OpenGL 3.3 is not available: {exc}"
            log.error("Viewport: %s", exc)

    def _init_gl(self) -> None:
        def compile_shader(src: str, kind) -> int:
            sh = GL.glCreateShader(kind)
            GL.glShaderSource(sh, src)
            GL.glCompileShader(sh)
            if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
                raise RuntimeError(GL.glGetShaderInfoLog(sh).decode(errors="replace"))
            return sh

        vs = compile_shader(_VERT, GL.GL_VERTEX_SHADER)
        fs = compile_shader(_FRAG, GL.GL_FRAGMENT_SHADER)
        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, vs)
        GL.glAttachShader(prog, fs)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(prog).decode(errors="replace"))
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        self._prog = prog
        for name in ("plate", "lut", "lut_size", "shaper_log", "shaper_range", "texel", "exposure",
                     "gamma", "contrast", "saturation", "sharpen", "channel", "invert", "warp", "use_warp",
                     "offset", "curve_pts", "curve_n", "chroma", "chroma_n", "chroma_tol", "chroma_invert",
                     "chroma_contrast", "passthru"):
            self._uniforms[name] = GL.glGetUniformLocation(prog, name)

        self._vao = GL.glGenVertexArrays(1)
        self._vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, 16 * 4, None, GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(8))
        GL.glBindVertexArray(0)

        self._tex = GL.glGenTextures(1)
        self._lut_tex = GL.glGenTextures(1)
        self._warp_tex = GL.glGenTextures(1)
        self._dirty_warp = self.warp is not None
        self._dirty_tex = self._image is not None
        self._dirty_lut = True

    def _upload_plate(self) -> None:
        src = self._image
        if self.legacy:
            rgb = IC.display(src, self.controls, self._lut)
            src = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), np.float32)], axis=-1)
        img = np.ascontiguousarray(src, dtype=np.float16)
        h, w = img.shape[:2]
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        if (w, h) != self._tex_size:
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_HALF_FLOAT, img)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            self._tex_size = (w, h)
        else:
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGBA, GL.GL_HALF_FLOAT, img)
        self._dirty_tex = False

    def _upload_lut(self) -> None:
        GL.glBindTexture(GL.GL_TEXTURE_3D, self._lut_tex)
        lut = self._lut.lut if self._lut is not None else _identity_lut(2)
        n = lut.shape[0]
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_RGB32F, n, n, n, 0, GL.GL_RGB, GL.GL_FLOAT,
                        np.ascontiguousarray(lut, np.float32))
        for p in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
            GL.glTexParameteri(GL.GL_TEXTURE_3D, p, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        self._dirty_lut = False

    def _upload_warp(self) -> None:
        m = self.warp
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._warp_tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RG32F, m.shape[1], m.shape[0], 0, GL.GL_RG, GL.GL_FLOAT, m)
        for prm in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, prm, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        self._dirty_warp = False

    def resizeGL(self, w: int, h: int) -> None:
        self._resized()

    def _resized(self) -> None:
        """New widget size. A view that is still exactly as fit() left it is
        fitted again; one the artist zoomed or panned keeps its zoom."""
        xf = self.xf
        if (self.width(), self.height()) == (xf.ww, xf.wh):
            return
        was_fit = self._fit_state is not None and self._fit_state == (xf.zoom, xf.cx, xf.cy, xf.img_w, xf.img_h)
        xf.resize(self.width(), self.height())
        if was_fit:
            xf.fit()
            self._remember_fit()

    def _remember_fit(self) -> None:
        xf = self.xf
        self._fit_state = (xf.zoom, xf.cx, xf.cy, xf.img_w, xf.img_h)

    def paintGL(self) -> None:
        self._resized()
        painter = QPainter(self)
        painter.beginNativePainting()
        # QPainter's core-profile engine keeps its own vertex array bound; put it
        # back after our drawing or every overlay below silently disappears.
        qt_vao = GL.glGetIntegerv(GL.GL_VERTEX_ARRAY_BINDING)
        qt_buf = GL.glGetIntegerv(GL.GL_ARRAY_BUFFER_BINDING)
        from rexjaw.ui import theme as _theme
        GL.glClearColor(*_theme.gl_rgb(_theme.VIEW_BG), 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        drew = False
        if self._gl_ok and self._image is not None and not self.missing:
            try:
                self._draw_plate()
                drew = True
            except Exception as exc:
                log.error("Viewport draw failed: %s", exc)
                self._gl_ok = False
        restore_qt_gl_state()
        GL.glBindVertexArray(int(qt_vao))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, int(qt_buf))
        painter.endNativePainting()
        self._draw_overlays(painter, drew)
        painter.end()

    def _draw_plate(self) -> None:
        if self._dirty_tex:
            self._upload_plate()
        if self._dirty_lut:
            self._upload_lut()
        warped = self.warp is not None
        if warped and self._dirty_warp:
            self._upload_warp()
        if warped:
            x0, y0, x1, y1 = self.warp_rect
            ax, ay = self.xf.image_to_widget(x0, y0)
            bx, by = self.xf.image_to_widget(x1, y1)
            l, r = 2 * ax / self.xf.ww - 1, 2 * bx / self.xf.ww - 1
            t, b = 1 - 2 * ay / self.xf.wh, 1 - 2 * by / self.xf.wh
        else:
            l, t, r, b = self.xf.image_rect_ndc()
        quad = np.array([l, t, 0, 0, r, t, 1, 0, l, b, 0, 1, r, b, 1, 1], np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, quad.nbytes, quad)

        GL.glUseProgram(self._prog)
        u = self._uniforms
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex)
        # Show crisp pixels when zoomed in far enough to inspect them.
        filt = GL.GL_NEAREST if self.xf.zoom * self._proxy >= 3 else GL.GL_LINEAR
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
        GL.glUniform1i(u["plate"], 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_3D, self._lut_tex)
        GL.glUniform1i(u["lut"], 1)
        lut = self._lut
        if lut is not None:
            GL.glUniform1f(u["lut_size"], float(lut.size))
            GL.glUniform1i(u["shaper_log"], int(lut.shaper.log))
            GL.glUniform2f(u["shaper_range"], lut.shaper.lo, lut.shaper.hi)
        else:
            GL.glUniform1f(u["lut_size"], 2.0)
            GL.glUniform1i(u["shaper_log"], 0)
            GL.glUniform2f(u["shaper_range"], 0.0, 1.0)
        tw, th = self._tex_size
        GL.glUniform2f(u["texel"], 1.0 / max(1, tw), 1.0 / max(1, th))
        c = self.controls
        GL.glUniform1f(u["exposure"], float(c["ic_exposure"]))
        GL.glUniform1f(u["gamma"], max(0.05, float(c["ic_gamma"])))
        GL.glUniform1f(u["contrast"], float(c["ic_contrast"]))
        GL.glUniform1f(u["saturation"], float(c["ic_saturation"]))
        GL.glUniform1f(u["sharpen"], float(c["ic_sharpen"]))
        GL.glUniform1i(u["channel"], CHANNEL_INDEX.get(c["ic_channel"], 0))
        GL.glUniform1i(u["invert"], int(bool(c["ic_invert"])))
        b = float(c["ic_brightness"])
        GL.glUniform3f(u["offset"], float(c["ic_red"]) + b, float(c["ic_green"]) + b, float(c["ic_blue"]) + b)
        pts = IC.parse_curve(c["ic_curve"]) if c["ic_curve"] else None
        if pts is None or IC.is_identity(pts):
            GL.glUniform1i(u["curve_n"], 0)
        else:
            GL.glUniform2fv(u["curve_pts"], len(pts), np.ascontiguousarray(pts, np.float32).ravel())
            GL.glUniform1i(u["curve_n"], len(pts))
        picks = IC.parse_chroma(c.get("ic_chroma", ""))
        if any(sg > 0 for sg, _c in picks):
            arr = np.array([[*col, float(sg)] for sg, col in picks], np.float32)
            GL.glUniform4fv(u["chroma"], len(arr), arr.ravel())
            GL.glUniform1i(u["chroma_n"], len(arr))
            GL.glUniform1f(u["chroma_tol"], float(c.get("ic_chroma_tol", 0.15)))
            GL.glUniform1i(u["chroma_invert"], int(bool(c.get("ic_chroma_invert", False))))
            GL.glUniform1f(u["chroma_contrast"], float(c.get("ic_chroma_contrast", 0.0)))
        else:
            GL.glUniform1i(u["chroma_n"], 0)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._warp_tex)
        GL.glUniform1i(u["warp"], 2)
        GL.glUniform1i(u["use_warp"], int(warped))
        GL.glUniform1i(u["passthru"], int(self.legacy))
        GL.glBindVertexArray(self._vao)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    # --------------------------------------------------------------- overlays

    def _draw_overlays(self, p: QPainter, drew: bool) -> None:
        p.setRenderHint(QPainter.Antialiasing, True)
        xf = self.xf
        x0, y0 = xf.image_to_widget(0, 0)
        x1, y1 = xf.image_to_widget(xf.img_w, xf.img_h)
        if self.show_display_window and (drew or self.missing):
            p.setPen(QPen(QColor(120, 126, 133), 1))
            p.drawRect(QRectF(QPointF(x0, y0), QPointF(x1, y1)))
        if self.show_safe_areas:
            for frac, col in ((0.9, QColor(235, 235, 228, 150)), (0.8, QColor(235, 235, 228, 90))):
                mx, my = (x1 - x0) * (1 - frac) / 2, (y1 - y0) * (1 - frac) / 2
                p.setPen(QPen(col, 1, Qt.DashLine))
                p.drawRect(QRectF(QPointF(x0 + mx, y0 + my), QPointF(x1 - mx, y1 - my)))
        if self.roi is not None:
            a = xf.image_to_widget(self.roi.left(), self.roi.top())
            b = xf.image_to_widget(self.roi.right(), self.roi.bottom())
            p.setPen(QPen(QColor(90, 200, 250), 1))
            p.drawRect(QRectF(QPointF(*a), QPointF(*b)))
        p.setFont(QFont(self.font().family(), 10))
        p.setPen(QColor(200, 204, 208))
        if self.missing:
            p.drawText(self.rect(), Qt.AlignCenter, f"Frame {self.frame} is missing")
        elif not drew:
            p.setPen(QColor(110, 116, 122))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
        if drew or self.missing:
            p.setPen(QColor(160, 166, 172))
            zoom = f"{xf.zoom * 100:.0f}%"
            proxy = "" if self._proxy == 1 else f"  proxy 1/{self._proxy}"
            p.drawText(8, 18, f"frame {self.frame}   {zoom}{proxy}")
        for fn in list(self.overlays):
            p.save()
            try:
                fn(p, xf, self.frame)
            except Exception:
                log.exception("Viewport overlay failed")
            p.restore()

    # ------------------------------------------------------------------ input

    def wheelEvent(self, e) -> None:
        # Wheel away from the user zooms in, towards the user zooms out (the
        # artists asked for this; it was the other way round, as in 3DE).
        steps = e.angleDelta().y() / 120.0
        if steps:
            pos = e.position()
            if getattr(self, "wheel_invert", False):      # Preferences: Invert Mousewheel, Zooming Only
                steps = -steps
            self.xf.zoom_about(pos.x(), pos.y(), getattr(self, "wheel_zoom", 1.2) ** steps)
            self.view_changed.emit()
            self.update()

    def enterEvent(self, e) -> None:
        # keys follow the mouse: over the plate they are the tracking keys again
        from rexjaw.ui.view3d.widget3d import typing

        if not typing():
            self.setFocus(Qt.MouseFocusReason)
        super().enterEvent(e)

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        ix, iy = self.xf.widget_to_image(pos.x(), pos.y())
        for g in list(self.grabbers):
            try:
                took = bool(g.press(e, ix, iy))
            except Exception:
                log.exception("Viewport grabber press failed")
                took = False
            if took:
                self._drag = ("grab", g, None)
                self.update()
                return
        alt = e.modifiers() & Qt.AltModifier
        if alt and e.button() == Qt.LeftButton and hasattr(self.tool, "alt_press") and self.tool.alt_press(e):
            self._drag = ("alt", pos.x(), pos.y())      # the tool selects with Alt+left
            self.update()
        elif e.button() == Qt.MiddleButton or (alt and e.button() == Qt.LeftButton):
            self._drag = ("pan", pos.x(), pos.y())
        elif alt and e.button() == Qt.RightButton:
            self._drag = ("zoom", pos.x(), pos.y())
            self._zoom_anchor = (pos.x(), pos.y())
        elif self._tool_call("press", e, *self.xf.widget_to_image(pos.x(), pos.y())):
            self._drag = ("tool", pos.x(), pos.y())
            self.update()
        elif e.button() == Qt.RightButton:
            self._drag = ("zoom", pos.x(), pos.y())
            self._zoom_anchor = (pos.x(), pos.y())
        elif e.button() == Qt.LeftButton and e.modifiers() & Qt.ShiftModifier:
            ix, iy = self.xf.widget_to_image(pos.x(), pos.y())
            self._drag = ("roi", ix, iy)
            self.roi = QRectF(ix, iy, 0, 0)
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        ix, iy = self.xf.widget_to_image(pos.x(), pos.y())
        self.pixel_hover.emit(ix, iy, self.sample(ix, iy))
        if self._drag and self._drag[0] == "grab":
            try:
                self._drag[1].move(e, ix, iy)
            except Exception:
                log.exception("Viewport grabber move failed")
            self.update()
            return
        if not self._drag or self._drag[0] == "tool":
            if self._tool_call("move", e, ix, iy):
                self.update()
            return
        mode, lx, ly = self._drag
        if mode == "alt":
            if hasattr(self.tool, "alt_move"):
                self.tool.alt_move(e)
            self.update()
            return
        if mode == "pan":
            self.xf.pan(pos.x() - lx, pos.y() - ly)
            self._drag = ("pan", pos.x(), pos.y())
        elif mode == "zoom":
            ax, ay = self._zoom_anchor
            self.xf.zoom_about(ax, ay, 1.01 ** (pos.x() - lx))
            self._drag = ("zoom", pos.x(), pos.y())
        elif mode == "roi":
            self.roi = QRectF(QPointF(lx, ly), QPointF(ix, iy)).normalized()
        self.view_changed.emit()
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._drag and self._drag[0] == "grab":
            pos = e.position()
            g, self._drag = self._drag[1], None
            try:
                g.release(e, *self.xf.widget_to_image(pos.x(), pos.y()))
            except Exception:
                log.exception("Viewport grabber release failed")
            self.update()
            return
        if self._drag and self._drag[0] == "tool":
            pos = e.position()
            self._tool_call("release", e, *self.xf.widget_to_image(pos.x(), pos.y()))
        if self._drag and self._drag[0] == "alt" and hasattr(self.tool, "alt_release"):
            self.tool.alt_release(e)
        if self._drag and self._drag[0] == "roi" and self.roi is not None and self.roi.width() < 2:
            self.roi = None
        self._drag = None
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.MiddleButton:
            self.fit()
            return
        pos = e.position()
        if self._tool_call("double_click", e, *self.xf.widget_to_image(pos.x(), pos.y())):
            self.update()

    def event(self, e) -> bool:
        # A shape being drawn takes Enter, Backspace and Esc before the shortcuts on
        # those keys do (Enter is Set Next Camera)
        if e.type() == QEvent.ShortcutOverride and not e.modifiers() & ~Qt.KeypadModifier \
                and e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Backspace, Qt.Key_Escape) \
                and getattr(self.tool, "drawing", False):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        if self._drag and self._drag[0] == "grab" and e.key() == Qt.Key_Escape:
            g, self._drag = self._drag[1], None
            try:
                g.cancel()
            except Exception:
                log.exception("Viewport grabber cancel failed")
            self.update()
            return
        if self._tool_call("key", e):
            self.update()
            return
        super().keyPressEvent(e)


def _identity_lut(n: int) -> np.ndarray:
    a = np.linspace(0, 1, n, dtype=np.float32)
    b, g, r = np.meshgrid(a, a, a, indexing="ij")
    return np.stack([r, g, b], -1)
