"""OpenGL 3.3 core drawing for the 3D panes and the geometry-over-plate overlay.

One Renderer per GL context. Callers must restore QPainter's vertex-array and
buffer bindings afterwards (see ``Viewport2D.paintGL``); ``Renderer.begin`` /
``end`` do that.
"""
from __future__ import annotations

import ctypes
import logging

import numpy as np
from OpenGL import GL

log = logging.getLogger("rexjaw.view3d")

_LINE_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
uniform mat4 mvp;
uniform float psize;
out vec4 vcol;
void main() { vcol = col; gl_Position = mvp * vec4(pos, 1.0); gl_PointSize = psize; }
"""
_LINE_FS = """
#version 330 core
in vec4 vcol;
uniform int round_pts;
out vec4 color;
void main() {
    if (round_pts == 1) {
        vec2 d = gl_PointCoord - vec2(0.5);
        if (dot(d, d) > 0.25) discard;
    }
    color = vcol;
}
"""

# Shared display transform (same shaper + 3D LUT as the 2D viewport).
_LUT_GLSL = """
uniform sampler3D lut;
uniform float lut_size;
uniform int shaper_log;
uniform vec2 shaper_range;
uniform float exposure;
vec3 to_display(vec3 c) {
    c *= exp2(exposure);
    vec3 s;
    if (shaper_log == 1) s = (log2(max(c, vec3(exp2(shaper_range.x)))) - shaper_range.x)
                             / (shaper_range.y - shaper_range.x);
    else s = (c - shaper_range.x) / (shaper_range.y - shaper_range.x);
    s = clamp(s, 0.0, 1.0);
    return texture(lut, s * ((lut_size - 1.0) / lut_size) + 0.5 / lut_size).rgb;
}
"""

_MESH_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 tuv;   // projected plate (u*d, v*d, d) + valid flag
uniform mat4 mvp;
uniform mat4 mv;
out vec3 vpos;
out vec4 vuv;
void main() { vuv = tuv; vpos = (mv * vec4(pos, 1.0)).xyz; gl_Position = mvp * vec4(pos, 1.0); }
"""
_MESH_FS = """
#version 330 core
in vec3 vpos;
in vec4 vuv;
uniform vec4 base;
uniform int textured;     // 0 shaded, 1 projected plate, 2 |plate - projected| difference
uniform sampler2D plate;
uniform sampler2D cur_plate;
uniform vec2 viewport_px;
uniform vec4 plate_rect;  // difference: widget rect of the current plate (x0, y0, x1, y1)
uniform float gain;
out vec4 color;
""" + _LUT_GLSL + """
void main() {
    vec3 n = normalize(cross(dFdx(vpos), dFdy(vpos)));
    float l = 0.35 + 0.65 * abs(dot(n, normalize(-vpos)));
    vec4 c = vec4(base.rgb * l, base.a);
    vec2 tc = vuv.xy / max(vuv.z, 1e-12);
    if (textured >= 1 && vuv.w > 0.999 && all(greaterThanEqual(tc, vec2(0.0)))
        && all(lessThanEqual(tc, vec2(1.0)))) {
        vec3 p = texture(plate, tc).rgb;
        if (textured == 2) {
            vec2 f = vec2(gl_FragCoord.x, viewport_px.y - gl_FragCoord.y);
            vec2 q = (f - plate_rect.xy) / (plate_rect.zw - plate_rect.xy);
            vec3 cur = texture(cur_plate, q).rgb;
            c = vec4(to_display(abs(p - cur) * gain), 1.0);
        } else {
            c = vec4(to_display(p), base.a);
        }
    } else if (textured == 2) {
        discard;
    }
    color = c;
}
"""

_IMG_VS = """
#version 330 core
layout(location = 0) in vec2 ndc;
layout(location = 1) in vec2 uv;
out vec2 vuv;
void main() { vuv = uv; gl_Position = vec4(ndc, 0.999, 1.0); }
"""
_IMG_FS = """
#version 330 core
in vec2 vuv;
uniform sampler2D plate;
uniform float dim;
out vec4 color;
""" + _LUT_GLSL + """
void main() {
    if (any(lessThan(vuv, vec2(0.0))) || any(greaterThan(vuv, vec2(1.0)))) { color = vec4(0, 0, 0, 1); return; }
    color = vec4(to_display(texture(plate, vuv).rgb) * dim, 1.0);
}
"""


def _compile(vs: str, fs: str) -> int:
    def sh(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode(errors="replace"))
        return s

    a, b = sh(vs, GL.GL_VERTEX_SHADER), sh(fs, GL.GL_FRAGMENT_SHADER)
    p = GL.glCreateProgram()
    GL.glAttachShader(p, a)
    GL.glAttachShader(p, b)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
    GL.glDeleteShader(a)
    GL.glDeleteShader(b)
    return p


def _mat(m: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(m, np.float32).T)  # column-major for GL


class Texture:
    """A float plate texture uploaded from a (h, w, 4) array, re-uploaded on change."""

    def __init__(self):
        self.id = GL.glGenTextures(1)
        self.size = (0, 0)
        self.source = None

    def upload(self, img: np.ndarray | None) -> bool:
        if img is None:
            return False
        if img is self.source:
            return True
        a = np.ascontiguousarray(img, np.float16)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 4, 2)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float16)], 2)
        h, w = a.shape[:2]
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.id)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_HALF_FLOAT, a)
        for p in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, p, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        self.size, self.source = (w, h), img
        return True


class Renderer:
    def __init__(self):
        self.line = _compile(_LINE_VS, _LINE_FS)
        self.mesh = _compile(_MESH_VS, _MESH_FS)
        self.img = _compile(_IMG_VS, _IMG_FS)
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.plate = Texture()     # texture projected onto geometry / shown behind
        self.cur = Texture()       # current plate for the difference compare
        self.lut_tex = GL.glGenTextures(1)
        self.lut_src = object()
        self.lut = None
        self.exposure = 0.0
        self._u: dict[tuple[int, str], int] = {}
        self._saved = (0, 0)

    # ------------------------------------------------------------- plumbing

    def u(self, prog: int, name: str) -> int:
        k = (prog, name)
        if k not in self._u:
            self._u[k] = GL.glGetUniformLocation(prog, name)
        return self._u[k]

    def begin(self) -> None:
        self._saved = (int(GL.glGetIntegerv(GL.GL_VERTEX_ARRAY_BINDING)),
                       int(GL.glGetIntegerv(GL.GL_ARRAY_BUFFER_BINDING)))

    def end(self) -> None:
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindVertexArray(self._saved[0])
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._saved[1])

    def _upload(self, data: np.ndarray, layout: list[tuple[int, int]]) -> None:
        """Interleaved float32 rows; layout = [(location, components), ...]."""
        data = np.ascontiguousarray(data, np.float32)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
        stride = data.shape[1] * 4
        off = 0
        for loc in range(4):
            GL.glDisableVertexAttribArray(loc)
        for loc, n in layout:
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, n, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(off))
            off += n * 4

    def set_lut(self, lut) -> None:
        if lut is self.lut_src:
            return
        self.lut_src, self.lut = lut, lut
        GL.glBindTexture(GL.GL_TEXTURE_3D, self.lut_tex)
        if lut is not None:
            arr = lut.lut
        else:
            a = np.linspace(0, 1, 2, dtype=np.float32)
            b, g, r = np.meshgrid(a, a, a, indexing="ij")
            arr = np.stack([r, g, b], -1)
        n = arr.shape[0]
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_RGB32F, n, n, n, 0, GL.GL_RGB, GL.GL_FLOAT,
                        np.ascontiguousarray(arr, np.float32))
        for p in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
            GL.glTexParameteri(GL.GL_TEXTURE_3D, p, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)

    def _lut_uniforms(self, prog: int, unit: int = 3) -> None:
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_3D, self.lut_tex)
        GL.glUniform1i(self.u(prog, "lut"), unit)
        lut = self.lut
        if lut is not None:
            GL.glUniform1f(self.u(prog, "lut_size"), float(lut.size))
            GL.glUniform1i(self.u(prog, "shaper_log"), int(lut.shaper.log))
            GL.glUniform2f(self.u(prog, "shaper_range"), lut.shaper.lo, lut.shaper.hi)
        else:
            GL.glUniform1f(self.u(prog, "lut_size"), 2.0)
            GL.glUniform1i(self.u(prog, "shaper_log"), 0)
            GL.glUniform2f(self.u(prog, "shaper_range"), 0.0, 1.0)
        GL.glUniform1f(self.u(prog, "exposure"), float(self.exposure))

    # ---------------------------------------------------------------- draws

    def lines(self, mvp, seg: np.ndarray, rgba, width: float = 1.0, depth: bool = True,
              prim=GL.GL_LINES) -> None:
        if len(seg) == 0:
            return
        col = np.broadcast_to(np.asarray(rgba, np.float32), (len(seg), 4))
        self._upload(np.c_[np.asarray(seg, np.float32), col], [(0, 3), (1, 4)])
        GL.glUseProgram(self.line)
        GL.glUniformMatrix4fv(self.u(self.line, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        GL.glUniform1i(self.u(self.line, "round_pts"), 0)
        GL.glUniform1f(self.u(self.line, "psize"), 1.0)
        self._state(depth, blend=True)
        try:
            GL.glLineWidth(float(width))
        except Exception:  # core profiles may reject wide lines
            pass
        GL.glDrawArrays(prim, 0, len(seg))
        GL.glLineWidth(1.0)

    def points(self, mvp, pts: np.ndarray, rgba: np.ndarray, size: float, depth: bool = True) -> None:
        if len(pts) == 0:
            return
        col = np.broadcast_to(np.asarray(rgba, np.float32), (len(pts), 4))
        self._upload(np.c_[np.asarray(pts, np.float32), col], [(0, 3), (1, 4)])
        GL.glUseProgram(self.line)
        GL.glUniformMatrix4fv(self.u(self.line, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        GL.glUniform1i(self.u(self.line, "round_pts"), 1)
        GL.glUniform1f(self.u(self.line, "psize"), float(size))
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._state(depth, blend=True)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(pts))

    def triangles(self, mvp, mv, verts: np.ndarray, tris: np.ndarray, rgba, tuv: np.ndarray | None = None,
                  mode: int = 0, depth: bool = True, write_depth: bool = True, blend: bool = False,
                  extra: dict | None = None) -> None:
        """Shaded triangles; tuv (N, 4) per-vertex plate uv, valid, projector depth; mode 1 projected
        plate, 2 difference against the current plate (extra: viewport_px, plate_rect, gain)."""
        if len(tris) == 0:
            return
        v = np.asarray(verts, np.float32)[tris.reshape(-1)]
        if tuv is None:
            t = np.zeros((len(v), 4), np.float32)
        else:
            q = np.asarray(tuv, np.float64)
            d = q[:, 3] if q.shape[1] > 3 else np.ones(len(q))
            t = np.stack([q[:, 0] * d, q[:, 1] * d, d, q[:, 2]], 1).astype(np.float32)[tris.reshape(-1)]
        self._upload(np.c_[v, t], [(0, 3), (1, 4)])
        p = self.mesh
        GL.glUseProgram(p)
        GL.glUniformMatrix4fv(self.u(p, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        GL.glUniformMatrix4fv(self.u(p, "mv"), 1, GL.GL_FALSE, _mat(mv))
        GL.glUniform4f(self.u(p, "base"), *[float(x) for x in rgba])
        GL.glUniform1i(self.u(p, "textured"), int(mode if tuv is not None else 0))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.plate.id)
        GL.glUniform1i(self.u(p, "plate"), 1)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.cur.id)
        GL.glUniform1i(self.u(p, "cur_plate"), 2)
        ex = extra or {}
        GL.glUniform2f(self.u(p, "viewport_px"), *[float(x) for x in ex.get("viewport_px", (1, 1))])
        GL.glUniform4f(self.u(p, "plate_rect"), *[float(x) for x in ex.get("plate_rect", (0, 0, 1, 1))])
        GL.glUniform1f(self.u(p, "gain"), float(ex.get("gain", 4.0)))
        self._lut_uniforms(p)
        self._state(depth, blend=blend)
        GL.glDepthMask(GL.GL_TRUE if write_depth else GL.GL_FALSE)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(v))
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glDepthMask(GL.GL_TRUE)

    def depth_only(self, mvp, mv, verts, tris) -> None:
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        self.triangles(mvp, mv, verts, tris, (0, 0, 0, 0))
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)

    def image_grid(self, ndc: np.ndarray, uv: np.ndarray, nx: int, ny: int, dim: float = 1.0) -> None:
        """Plate drawn on a (ny, nx) grid of NDC positions with plate uvs (distortion-aware)."""
        idx = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                idx += [a, a + 1, a + nx, a + 1, a + nx + 1, a + nx]
        idx = np.array(idx, np.int64)
        data = np.c_[np.asarray(ndc, np.float32)[idx], np.asarray(uv, np.float32)[idx]]
        self._upload(data, [(0, 2), (1, 2)])
        GL.glUseProgram(self.img)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.plate.id)
        GL.glUniform1i(self.u(self.img, "plate"), 1)
        GL.glUniform1f(self.u(self.img, "dim"), float(dim))
        self._lut_uniforms(self.img)
        self._state(False, blend=False)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(data))

    @staticmethod
    def _state(depth: bool, blend: bool) -> None:
        if depth:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
        else:
            GL.glDisable(GL.GL_DEPTH_TEST)
        if blend:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        else:
            GL.glDisable(GL.GL_BLEND)
