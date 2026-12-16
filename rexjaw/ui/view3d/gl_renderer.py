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
_POINT_FS = """
#version 330 core
in vec4 vcol;
out vec4 color;
void main() {
    float r = length(gl_PointCoord - vec2(0.5));
    float edge = max(fwidth(r), 1e-4);
    float a = 1.0 - smoothstep(0.5 - edge, 0.5, r);
    if (a <= 0.0) discard;
    color = vec4(vcol.rgb, vcol.a * a);
}
"""

# Lines are drawn as strips of two triangles with soft edges: smooth at any
# width, also where the driver refuses wide GL lines (core profile).
_SEG_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
uniform mat4 mvp;
out vec4 gcol;
void main() { gcol = col; gl_Position = mvp * vec4(pos, 1.0); }
"""
_SEG_GS = """
#version 330 core
layout(lines) in;
layout(triangle_strip, max_vertices = 4) out;
in vec4 gcol[];
uniform vec2 viewport;
uniform float width;
out vec4 vcol;
noperspective out float across;
void main() {
    vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
    vec4 ca = gcol[0], cb = gcol[1];
    if (ca.a < 0.0 || cb.a < 0.0) return;            // a vertex marked unusable (lines_indexed)
    // cut the segment at the near plane, so it can be placed on the screen
    float da = a.z + a.w, db = b.z + b.w;
    if (da <= 0.0 && db <= 0.0) return;
    float eps = 1e-6;
    if (da < 0.0) { float t = da / (da - db) + eps; a = mix(a, b, t); ca = mix(ca, cb, t); }
    else if (db < 0.0) { float t = db / (db - da) + eps; b = mix(b, a, t); cb = mix(cb, ca, t); }
    if (a.w <= 0.0 || b.w <= 0.0) return;
    vec2 sa = a.xy / a.w * viewport * 0.5, sb = b.xy / b.w * viewport * 0.5;
    vec2 d = sb - sa;
    float len = length(d);
    d = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    float half_w = width * 0.5 + 1.0;                 // one pixel of soft edge
    vec2 n = vec2(-d.y, d.x) * half_w * 2.0 / viewport;
    vcol = ca; across = -half_w; gl_Position = a + vec4(-n * a.w, 0.0, 0.0); EmitVertex();
    vcol = ca; across = half_w; gl_Position = a + vec4(n * a.w, 0.0, 0.0); EmitVertex();
    vcol = cb; across = -half_w; gl_Position = b + vec4(-n * b.w, 0.0, 0.0); EmitVertex();
    vcol = cb; across = half_w; gl_Position = b + vec4(n * b.w, 0.0, 0.0); EmitVertex();
    EndPrimitive();
}
"""
_SEG_FS = """
#version 330 core
in vec4 vcol;
noperspective in float across;
uniform float width;
out vec4 color;
void main() {
    float a = clamp(width * 0.5 + 0.5 - abs(across), 0.0, 1.0);
    if (a <= 0.0) discard;
    color = vec4(vcol.rgb, vcol.a * a);
}
"""

# Geometry over the plate as shot (lens distortion): the vertex goes through the
# pinhole to its ideal plate pixel, then a grid of where the lens model puts
# each ideal pixel (a float texture, bilinear between nodes) gives the plate
# pixel it is shown at. No per-vertex work on the CPU from frame to frame.
_WARP_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
layout(location = 2) in vec4 vcol;
uniform mat4 mv;            // model to camera space
uniform vec4 intr;          // fx, fy, cx, cy (ideal plate pixels)
uniform sampler2D warp;     // per grid node: plate pixel (rg), usable (b)
uniform vec4 dom;           // x0, y0, x1, y1 of the grid, ideal pixels
uniform vec2 grid;          // nodes across, down
uniform vec4 to_ndc;        // ndc.xy = plate pixel * to_ndc.xy + to_ndc.zw
uniform vec2 nf;            // near, far
uniform int strict;         // lines: a vertex the lens model cannot place is unusable
out vec4 gcol;
out vec3 gcam;
out vec4 gvcol;
void main() {
    gcol = col;
    gvcol = vcol;
    gcam = (mv * vec4(pos, 1.0)).xyz;
    vec3 c = (mv * vec4(pos, 1.0)).xyz;
    float d = -c.z;
    if (d <= nf.x) { gcol.a = -1.0; gl_Position = vec4(0.0, 0.0, 0.0, 1.0); return; }
    vec2 ideal = vec2(intr.z + intr.x * c.x / d, intr.w - intr.y * c.y / d);
    vec2 t = (ideal - dom.xy) / (dom.zw - dom.xy);
    vec2 px = ideal;
    if (all(greaterThanEqual(t, vec2(0.0))) && all(lessThanEqual(t, vec2(1.0)))) {
        vec4 s = texture(warp, (t * (grid - 1.0) + 0.5) / grid);
        px = s.xy;
        if (strict == 1 && s.z < 0.999) gcol.a = -1.0;
    } else if (strict == 1) {
        gcol.a = -1.0;
    }
    float z = (nf.y + nf.x) / (nf.y - nf.x) - 2.0 * nf.y * nf.x / ((nf.y - nf.x) * d);
    gl_Position = vec4(px * to_ndc.xy + to_ndc.zw, z, 1.0);
}
"""
_WARP_TRI_GS = """
#version 330 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
in vec4 gcol[];
void main() {
    if (gcol[0].a < 0.0 || gcol[1].a < 0.0 || gcol[2].a < 0.0) return;
    for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }
    EndPrimitive();
}
"""
_DEPTH_FS = """
#version 330 core
out vec4 color;
void main() { color = vec4(0.0); }
"""
# the same faces, shaded by _MESH_FS
_WARP_SHADE_GS = """
#version 330 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
in vec4 gcol[];
in vec3 gcam[];
in vec4 gvcol[];
out vec3 vpos;
out vec4 vuv;
out vec4 vc;
void main() {
    if (gcol[0].a < 0.0 || gcol[1].a < 0.0 || gcol[2].a < 0.0) return;
    for (int i = 0; i < 3; i++) {
        vpos = gcam[i]; vuv = vec4(0.0); vc = gvcol[i];
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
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
layout(location = 2) in vec4 vcol;  // per vertex colour (a = 1) or none (a = 0)
uniform mat4 mvp;
uniform mat4 mv;
out vec3 vpos;
out vec4 vuv;
out vec4 vc;
void main() { vuv = tuv; vc = vcol; vpos = (mv * vec4(pos, 1.0)).xyz; gl_Position = mvp * vec4(pos, 1.0); }
"""
_MESH_FS = """
#version 330 core
in vec3 vpos;
in vec4 vuv;
in vec4 vc;
uniform vec4 base;
uniform int textured;     // 0 shaded, 1 projected plate, 2 |plate - projected| difference, 3 UV map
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
    vec4 c = vec4((vc.a > 0.5 ? vc.rgb : base.rgb) * l, base.a);
    vec2 tc = vuv.xy / max(vuv.z, 1e-12);
    if (textured == 3 && vuv.w > 0.999) {
        vec4 p = texture(plate, fract(tc));
        vec3 tint = vc.a > 0.5 ? vc.rgb : vec3(1.0);
        c = vec4(to_display(p.rgb) * tint * l, base.a * p.a);
    } else if (textured >= 1 && vuv.w > 0.999 && all(greaterThanEqual(tc, vec2(0.0)))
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

# the 3D drawn off screen (premultiplied alpha), laid over the plate on a warp grid
_COMP_FS = """
#version 330 core
in vec2 vuv;
uniform sampler2D scene;
out vec4 color;
void main() { color = texture(scene, vuv); }
"""


def _compile(vs: str, fs: str, gs: str | None = None) -> int:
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
    g = sh(gs, GL.GL_GEOMETRY_SHADER) if gs else None
    if g is not None:
        GL.glAttachShader(p, g)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
    GL.glDeleteShader(a)
    GL.glDeleteShader(b)
    if g is not None:
        GL.glDeleteShader(g)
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


class Offscreen:
    """An RGBA8 colour texture plus depth target to draw the 3D into, resized on demand."""

    def __init__(self):
        self.fbo = GL.glGenFramebuffers(1)
        self.tex = GL.glGenTextures(1)
        self.depth = GL.glGenRenderbuffers(1)
        self.size = (0, 0)

    def bind(self, w: int, h: int) -> None:
        w, h = max(1, int(w)), max(1, int(h))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        if (w, h) != self.size:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
            for p in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, p, GL.GL_CLAMP_TO_EDGE)
            for p in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, p, GL.GL_LINEAR)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.tex, 0)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth)
            if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError("offscreen framebuffer incomplete")
            self.size = (w, h)
        GL.glViewport(0, 0, w, h)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)


class Renderer:
    def __init__(self):
        self.point = _compile(_LINE_VS, _POINT_FS)
        self.line = _compile(_SEG_VS, _SEG_FS, _SEG_GS)
        self.mesh = _compile(_MESH_VS, _MESH_FS)
        self.img = _compile(_IMG_VS, _IMG_FS)
        self.comp = _compile(_IMG_VS, _COMP_FS)
        self.wline = None          # lines / depth through a lens grid: made on first use
        self.wtri = None
        self.wshade = None
        self.warp_tex = None
        self.warp_key = None
        self.offscreen = None      # Offscreen, made on first use
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)
        self.plate = Texture()     # texture projected onto geometry / shown behind
        self.cur = Texture()       # current plate for the difference compare
        self.lut_tex = GL.glGenTextures(1)
        self.lut_src = object()
        self.lut = None
        self.exposure = 0.0
        self._u: dict[tuple[int, str], int] = {}
        self._saved = (0, 0)
        # key -> (buffer, vertex count): geometry that stays the same from frame
        # to frame (a model, a lidar scan) is uploaded once, not on every draw
        self._static: dict = {}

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

    STATIC_MAX = 16

    def _static_buffer(self, key, make) -> tuple[int, int]:
        hit = self._static.pop(key, None)
        if hit is None:
            data = np.ascontiguousarray(make(), np.float32).reshape(-1, 3)
            buf = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data if len(data) else None, GL.GL_STATIC_DRAW)
            hit = (buf, len(data))
            while len(self._static) >= self.STATIC_MAX:          # least recently used goes
                old = self._static.pop(next(iter(self._static)))
                GL.glDeleteBuffers(1, [old[0]])
        self._static[key] = hit                                  # most recent last
        return hit

    def _bind_static(self, buf: int, rgba) -> None:
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
        for loc in range(4):
            GL.glDisableVertexAttribArray(loc)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, ctypes.c_void_p(0))
        GL.glVertexAttrib4f(1, *[float(x) for x in rgba])        # one colour for all

    def lines_static(self, key, mvp, make, rgba, width: float = 1.0, depth: bool = True) -> None:
        """lines() for geometry that does not change between draws: make() gives
        the (2n, 3) segment ends the first time `key` is seen."""
        buf, n = self._static_buffer(("lines", key), make)
        if n == 0:
            return
        self._bind_static(buf, rgba)
        GL.glUseProgram(self.line)
        GL.glUniformMatrix4fv(self.u(self.line, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        GL.glUniform2f(self.u(self.line, "viewport"), float(vp[2]), float(vp[3]))
        GL.glUniform1f(self.u(self.line, "width"), float(width))
        self._state(depth, blend=True)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDrawArrays(GL.GL_LINES, 0, n)
        GL.glDepthMask(GL.GL_TRUE)

    def points_static(self, key, mvp, make, rgba, size: float, depth: bool = True) -> None:
        """points() for a point cloud that does not change between draws."""
        buf, n = self._static_buffer(("points", key), make)
        if n == 0:
            return
        self._bind_static(buf, rgba)
        GL.glUseProgram(self.point)
        GL.glUniformMatrix4fv(self.u(self.point, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        GL.glUniform1f(self.u(self.point, "psize"), float(size))
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._state(depth, blend=True)
        GL.glDrawArrays(GL.GL_POINTS, 0, n)

    def triangles_static(self, key, mvp, mv, make, rgba, write_depth: bool = True, blend: bool = False,
                         vcol=None, wu: dict | None = None) -> None:
        """Untextured triangles() for geometry that does not change between
        draws: make() gives the (3n, 3) corners the first time `key` is seen,
        vcol() their colours. With `wu` they are placed through the lens grid
        (set_warp first) instead of by `mvp`."""
        buf, n = self._static_buffer(("tris", key), make)
        cbuf = self._static_buffer(("vcol", key), vcol)[0] if vcol is not None and n else None
        if n == 0:
            return
        self._bind_static(buf, (0.0, 0.0, 0.0, 0.0))        # location 1 = plate uv: none
        if cbuf is None:
            GL.glDisableVertexAttribArray(2)
            GL.glVertexAttrib4f(2, 0.0, 0.0, 0.0, 0.0)      # no vertex colours
        else:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, cbuf)
            GL.glEnableVertexAttribArray(2)                 # three floats: its alpha reads as 1
            GL.glVertexAttribPointer(2, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, ctypes.c_void_p(0))
        if wu is None:
            p = self.mesh
            GL.glUseProgram(p)
            GL.glUniformMatrix4fv(self.u(p, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
            GL.glUniformMatrix4fv(self.u(p, "mv"), 1, GL.GL_FALSE, _mat(mv))
        else:
            if self.wshade is None:
                self.wshade = _compile(_WARP_VS, _MESH_FS, _WARP_SHADE_GS)
            p = self.wshade
            self._warp_uniforms(p, mv, wu, strict=False)
        GL.glUniform4f(self.u(p, "base"), *[float(x) for x in rgba])
        GL.glUniform1i(self.u(p, "textured"), 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.plate.id)
        GL.glUniform1i(self.u(p, "plate"), 1)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.cur.id)
        GL.glUniform1i(self.u(p, "cur_plate"), 2)
        GL.glUniform2f(self.u(p, "viewport_px"), 1.0, 1.0)
        GL.glUniform4f(self.u(p, "plate_rect"), 0.0, 0.0, 1.0, 1.0)
        GL.glUniform1f(self.u(p, "gain"), 4.0)
        self._lut_uniforms(p)
        self._state(True, blend=blend)
        GL.glDepthMask(GL.GL_TRUE if write_depth else GL.GL_FALSE)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, n)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glDepthMask(GL.GL_TRUE)

    # ------------------------------------------------- through a lens grid

    def set_warp(self, key, grid: np.ndarray) -> None:
        """The lens grid (ny, nx, 4) float32: plate pixel x, y, usable, 0. Uploaded
        when `key` changes (another lens, another frame of a dynamic lens)."""
        if self.wline is None:
            self.wline = _compile(_WARP_VS, _SEG_FS, _SEG_GS)
            self.wtri = _compile(_WARP_VS, _DEPTH_FS, _WARP_TRI_GS)
            self.warp_tex = int(GL.glGenTextures(1))
        if key == self.warp_key:
            return
        g = np.ascontiguousarray(grid, np.float32)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.warp_tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, g.shape[1], g.shape[0], 0, GL.GL_RGBA, GL.GL_FLOAT, g)
        for q in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, q, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        self.warp_key = key
        self.warp_shape = g.shape[:2]

    def _warp_uniforms(self, p: int, mv, wu: dict, strict: bool) -> None:
        GL.glUseProgram(p)
        GL.glUniformMatrix4fv(self.u(p, "mv"), 1, GL.GL_FALSE, _mat(mv))
        GL.glUniform4f(self.u(p, "intr"), *[float(x) for x in wu["intr"]])
        GL.glUniform4f(self.u(p, "dom"), *[float(x) for x in wu["dom"]])
        GL.glUniform4f(self.u(p, "to_ndc"), *[float(x) for x in wu["to_ndc"]])
        GL.glUniform2f(self.u(p, "nf"), float(wu["near"]), float(wu["far"]))
        ny, nx = self.warp_shape
        GL.glUniform2f(self.u(p, "grid"), float(nx), float(ny))
        GL.glUniform1i(self.u(p, "strict"), 1 if strict else 0)
        GL.glActiveTexture(GL.GL_TEXTURE4)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.warp_tex)
        GL.glUniform1i(self.u(p, "warp"), 4)

    def warp_lines_static(self, key, mv, make, rgba, wu: dict, width: float = 1.0, depth: bool = True) -> None:
        """lines_static() for the plate as shot: placed through the lens grid
        (set_warp first). A segment with an end the lens cannot place is left out."""
        buf, n = self._static_buffer(("lines", key), make)
        if n == 0:
            return
        self._bind_static(buf, rgba)
        self._warp_uniforms(self.wline, mv, wu, strict=True)
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        GL.glUniform2f(self.u(self.wline, "viewport"), float(vp[2]), float(vp[3]))
        GL.glUniform1f(self.u(self.wline, "width"), float(width))
        self._state(depth, blend=True)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDrawArrays(GL.GL_LINES, 0, n)
        GL.glDepthMask(GL.GL_TRUE)

    def warp_depth_static(self, key, mv, make, wu: dict) -> None:
        """Faces into the depth buffer only, placed through the lens grid (hidden lines)."""
        buf, n = self._static_buffer(("tris", key), make)
        if n == 0:
            return
        self._bind_static(buf, (0.0, 0.0, 0.0, 1.0))
        self._warp_uniforms(self.wtri, mv, wu, strict=False)
        self._state(True, blend=False)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.0, 1.0)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, n)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)

    # ---------------------------------------------------------------- draws

    def lines(self, mvp, seg: np.ndarray, rgba, width: float = 1.0, depth: bool = True,
              prim=GL.GL_LINES) -> None:
        if len(seg) == 0:
            return
        col = np.broadcast_to(np.asarray(rgba, np.float32), (len(seg), 4))
        self._upload(np.c_[np.asarray(seg, np.float32), col], [(0, 3), (1, 4)])
        GL.glUseProgram(self.line)
        GL.glUniformMatrix4fv(self.u(self.line, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        GL.glUniform2f(self.u(self.line, "viewport"), float(vp[2]), float(vp[3]))
        GL.glUniform1f(self.u(self.line, "width"), float(width))
        self._state(depth, blend=True)
        GL.glDepthMask(GL.GL_FALSE)      # soft edges must not hide what is drawn later
        GL.glDrawArrays(prim, 0, len(seg))
        GL.glDepthMask(GL.GL_TRUE)

    def lines_indexed(self, mvp, pts: np.ndarray, edges: np.ndarray, rgba, width: float = 1.0,
                      valid: np.ndarray | None = None, depth: bool = True) -> None:
        """lines() for a mesh's edges: the vertices once, the edges as an index
        buffer (the GPU picks the ends). Vertices with valid False are not drawn,
        nor are their edges."""
        if len(pts) == 0 or len(edges) == 0:
            return
        col = np.empty((len(pts), 4), np.float32)
        col[:] = np.asarray(rgba, np.float32)
        if valid is not None:
            col[~np.asarray(valid, bool), 3] = -1.0
        self._upload(np.c_[np.asarray(pts, np.float32), col], [(0, 3), (1, 4)])
        idx = np.ascontiguousarray(edges, np.uint32).reshape(-1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STREAM_DRAW)
        GL.glUseProgram(self.line)
        GL.glUniformMatrix4fv(self.u(self.line, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        GL.glUniform2f(self.u(self.line, "viewport"), float(vp[2]), float(vp[3]))
        GL.glUniform1f(self.u(self.line, "width"), float(width))
        self._state(depth, blend=True)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDrawElements(GL.GL_LINES, len(idx), GL.GL_UNSIGNED_INT, None)
        GL.glDepthMask(GL.GL_TRUE)

    def points(self, mvp, pts: np.ndarray, rgba: np.ndarray, size: float, depth: bool = True) -> None:
        if len(pts) == 0:
            return
        col = np.broadcast_to(np.asarray(rgba, np.float32), (len(pts), 4))
        self._upload(np.c_[np.asarray(pts, np.float32), col], [(0, 3), (1, 4)])
        GL.glUseProgram(self.point)
        GL.glUniformMatrix4fv(self.u(self.point, "mvp"), 1, GL.GL_FALSE, _mat(mvp))
        GL.glUniform1f(self.u(self.point, "psize"), float(size))
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._state(depth, blend=True)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(pts))

    def triangles(self, mvp, mv, verts: np.ndarray, tris: np.ndarray, rgba, tuv: np.ndarray | None = None,
                  mode: int = 0, depth: bool = True, write_depth: bool = True, blend: bool = False,
                  extra: dict | None = None, vcol: np.ndarray | None = None) -> None:
        """Shaded triangles; tuv (N, 4) per-vertex plate uv, valid, projector depth; mode 1 projected
        plate, 2 difference against the current plate (extra: viewport_px, plate_rect, gain)."""
        if len(tris) == 0:
            return
        tris = np.asarray(tris)
        # a model whose vertices are shared by its triangles (a scan: about 2
        # triangles per vertex) goes up once per vertex with an index buffer;
        # a few triangles of a big model are sent as their own corners
        indexed = len(verts) <= 3 * len(tris)
        sel = None if indexed else tris.reshape(-1)

        def per_corner(a):
            return a if sel is None else a[sel]

        v = per_corner(np.asarray(verts, np.float32))
        if tuv is None:
            t = np.zeros((len(v), 4), np.float32)
        else:
            q = np.asarray(tuv, np.float64)
            d = q[:, 3] if q.shape[1] > 3 else np.ones(len(q))
            t = per_corner(np.stack([q[:, 0] * d, q[:, 1] * d, d, q[:, 2]], 1).astype(np.float32))
        if vcol is not None and len(vcol) == len(verts):
            c = per_corner(np.asarray(vcol, np.float32)[:, :3])
            self._upload(np.c_[v, t, c, np.ones((len(c), 1), np.float32)], [(0, 3), (1, 4), (2, 4)])
        else:
            self._upload(np.c_[v, t], [(0, 3), (1, 4)])
            GL.glDisableVertexAttribArray(2)
            GL.glVertexAttrib4f(2, 0.0, 0.0, 0.0, 0.0)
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
        if indexed:
            idx = np.ascontiguousarray(tris, np.uint32).reshape(-1)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STREAM_DRAW)
            GL.glDrawElements(GL.GL_TRIANGLES, len(idx), GL.GL_UNSIGNED_INT, None)
        else:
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

    def composite_grid(self, tex: int, ndc: np.ndarray, uv: np.ndarray, nx: int, ny: int) -> None:
        """Lay a premultiplied-alpha texture (the offscreen 3D) over what is drawn,
        on a (ny, nx) grid of NDC positions with texture uvs (the lens warp)."""
        idx = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                idx += [a, a + 1, a + nx, a + 1, a + nx + 1, a + nx]
        idx = np.array(idx, np.int64)
        data = np.c_[np.asarray(ndc, np.float32)[idx], np.asarray(uv, np.float32)[idx]]
        self._upload(data, [(0, 2), (1, 2)])
        GL.glUseProgram(self.comp)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glUniform1i(self.u(self.comp, "scene"), 1)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(data))
        GL.glDisable(GL.GL_BLEND)

    @staticmethod
    def _state(depth: bool, blend: bool) -> None:
        if depth:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
        else:
            GL.glDisable(GL.GL_DEPTH_TEST)
        if blend:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        else:
            GL.glDisable(GL.GL_BLEND)
