"""Bug A regression tests: 3D model materials (OBJ/MTL, PLY, Lineup F5 & 3D Orientation F6)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import heavy, loader, mesh as mesh_mod  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from rexjaw.ui.view_transform import ViewTransform  # noqa: E402
from rexjaw.ui.view3d import gl_renderer, scene_draw  # noqa: E402
from rexjaw.ui.view3d.widget3d import View3DWidget  # noqa: E402

from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _write_png(path: Path, rgba: np.ndarray) -> None:
    import OpenImageIO as oiio

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.clip(np.round(rgba * 255.0), 0, 255), dtype=np.uint8)
    h, w, c = arr.shape
    spec = oiio.ImageSpec(w, h, c, oiio.UINT8)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None and out.open(str(path), spec)
    try:
        out.write_image(arr)
    finally:
        out.close()


def _write_quad_obj_with_mtl(tmp_path: Path, *, kd=(0.2, 0.8, 0.4), alpha=1.0,
                             with_tex=True, with_vcols=True, multi_mat=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    tex_path = tmp_path / "checker.png"
    if with_tex:
        img = np.zeros((4, 4, 4), dtype=np.float32)
        img[:2, :2] = (1.0, 0.0, 0.0, 1.0)
        img[:2, 2:] = (0.0, 1.0, 0.0, 1.0)
        img[2:, :2] = (0.0, 0.0, 1.0, 1.0)
        img[2:, 2:] = (1.0, 1.0, 0.0, 0.5)   # semi-transparent texel
        _write_png(tex_path, img)

    mtl_path = tmp_path / "model.mtl"
    if multi_mat:
        mtl_lines = [
            "newmtl body_red",
            "Kd 0.90 0.10 0.10",
            "d 1.0",
            "newmtl glass_blue",
            "Kd 0.20 0.50 0.95",
            "d 0.40",
            "newmtl decal_uv",
            "Kd 1.0 1.0 1.0",
            f"map_Kd {tex_path.name}",
        ]
    else:
        mtl_lines = [
            "newmtl mat_main",
            f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}",
            f"d {alpha:.4f}",
        ]
        if with_tex:
            mtl_lines.append(f"map_Kd {tex_path.name}")
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    # Quad placed in front of the solved camera (Z ~ -420) with UV seam on shared vertex 4
    if with_vcols:
        verts = [
            (-40.0, -40.0, -420.0, 1.0, 0.0, 0.0),
            (40.0, -40.0, -420.0, 0.0, 1.0, 0.0),
            (40.0, 40.0, -420.0, 0.0, 0.0, 1.0),
            (-40.0, 40.0, -420.0, 1.0, 1.0, 0.0),
        ]
    else:
        verts = [
            (-40.0, -40.0, -420.0),
            (40.0, -40.0, -420.0),
            (40.0, 40.0, -420.0),
            (-40.0, 40.0, -420.0),
        ]
    uvs = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (1.5, 0.5),  # UV seam reusing vertex 4 with tiled UV > 1.0
    ]
    obj_lines = ["mtllib model.mtl"]
    for v in verts:
        obj_lines.append("v " + " ".join(f"{x:.4f}" for x in v))
    for u, v in uvs:
        obj_lines.append(f"vt {u:.4f} {v:.4f}")
    if multi_mat:
        obj_lines.extend([
            "usemtl glass_blue",
            "f 1/1 2/2 3/3",
            "usemtl body_red",
            "f 1/1 3/3 4/4",
            "usemtl decal_uv",
            "f 1/1 3/3 4/5",
        ])
    else:
        obj_lines.extend([
            "usemtl mat_main",
            "f 1/1 2/2 3/3",
            "f 1/1 3/3 4/4",
            "f 1/1 3/3 4/5",
        ])
    obj_path = tmp_path / "model.obj"
    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return obj_path, tex_path


class _FakePlate:
    def __init__(self):
        self.id = 1
        self.source = None
        self.uploads: list[np.ndarray] = []

    def upload(self, img):
        if img is None:
            return False
        self.source = img
        self.uploads.append(np.array(img, copy=True))
        return True


class _RecordingRenderer:
    def __init__(self, lut=None):
        self.lut = lut
        self.exposure = 0.0
        self.plate = _FakePlate()
        self.cur = _FakePlate()
        self.calls: list[dict] = []
        self.static_calls: list[dict] = []

    def begin(self):
        pass

    def end(self):
        pass

    def set_lut(self, lut):
        self.lut = lut

    def depth_only(self, *args, **kwargs):     # hidden-line pass of the wireframes
        pass

    def lines(self, *args, **kwargs):
        pass

    def lines_static(self, *args, **kwargs):
        pass

    def points(self, *args, **kwargs):
        pass

    def points_static(self, *args, **kwargs):
        pass

    def triangles(self, mvp, mv, verts, tris, rgba, tuv=None, mode=0, depth=True,
                  write_depth=True, blend=False, extra=None, vcol=None):
        uploaded = None if self.plate.source is None else np.array(self.plate.source, copy=True)
        self.calls.append({
            "verts": np.array(verts, copy=True),
            "tris": np.array(tris, copy=True),
            "rgba": tuple(float(x) for x in rgba),
            "tuv": None if tuv is None else np.array(tuv, copy=True),
            "mode": int(mode),
            "write_depth": bool(write_depth),
            "blend": bool(blend),
            "vcol": None if vcol is None else np.array(vcol, copy=True),
            "uploaded": uploaded,
        })

    def triangles_static(self, key, mvp, mv, make, rgba, write_depth=True, blend=False, vcol=None, wu=None):
        tris_verts = make()
        self.static_calls.append({
            "key": key,
            "count": len(tris_verts),
            "rgba": tuple(float(x) for x in rgba),
            "write_depth": bool(write_depth),
            "blend": bool(blend),
            "vcol": None if vcol is None else vcol(),
        })


class _FakeGL:
    GL_SCISSOR_TEST = 1
    GL_DEPTH_BUFFER_BIT = 2
    GL_CULL_FACE = 3
    GL_BACK = 4
    GL_FRONT = 5

    def __getattr__(self, _name):
        return lambda *a, **kw: None


class _DummyPainter:
    pass


def test_obj_mtl_import_kd_alpha_map_kd_and_uv_seams(app, tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    obj_uv, tex_path = _write_quad_obj_with_mtl(tmp_path / "uv", kd=(0.2, 0.8, 0.4), alpha=0.6,
                                                 with_tex=True, with_vcols=True)
    obj_col, _ = _write_quad_obj_with_mtl(tmp_path / "kd", kd=(0.25, 0.75, 0.5), alpha=0.45,
                                           with_tex=False, with_vcols=False)
    obj_multi, _ = _write_quad_obj_with_mtl(tmp_path / "multi", multi_mat=True, with_tex=True, with_vcols=False)

    s, _truth, cam, _pts = solved_shot()
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        win.session.adopt(s.project, dirty=False)
        win.set_active_camera(cam.id)

        m_uv = win.view3d_geometry.import_file(str(obj_uv), unit="cm")
        assert m_uv is not None
        assert m_uv.visible and m_uv.show_polygons
        assert m_uv.alpha == pytest.approx(0.6)
        assert m_uv.color == "#33cc66"
        assert m_uv.texture_mapping == "uv"
        assert Path(m_uv.uv_map) == tex_path
        assert m_uv.vertex_colors is True

        md_uv = loader.mesh_data(win.session.project, m_uv)
        assert len(md_uv.vertices) == 5         # vertex 4 split at UV seam (0, 1) vs (1.5, 0.5)
        assert md_uv.uv is not None and md_uv.uv[4, 0] == pytest.approx(1.5)
        assert md_uv.colors is not None and np.allclose(md_uv.colors[4], [1.0, 1.0, 0.0])
        assert len(md_uv.materials) == 1
        assert md_uv.materials[0].kd == pytest.approx((0.2, 0.8, 0.4))
        assert len(md_uv.tri_material) == 3

        m_col = win.view3d_geometry.import_file(str(obj_col), unit="cm")
        assert m_col is not None
        assert m_col.visible and m_col.show_polygons
        assert m_col.alpha == pytest.approx(0.45)
        assert m_col.color == "#40bf80"
        assert m_col.texture_mapping == "none"
        assert m_col.vertex_colors is False

        m_multi = win.view3d_geometry.import_file(str(obj_multi), unit="cm")
        assert m_multi is not None
        assert m_multi.show_polygons   # 3DE's import look: lines over a faint fill
        assert m_multi.alpha == pytest.approx(0.32)
        assert m_multi.texture_mapping == "uv"
        md_multi = loader.mesh_data(win.session.project, m_multi)
        assert len(md_multi.vertices) == 5
        assert [mt.name for mt in md_multi.materials] == ["glass_blue", "body_red", "decal_uv"]
        assert list(md_multi.tri_material) == [0, 1, 2]
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_ply_and_heavy_proxy_preserve_vertex_colors(tmp_path):
    ply = tmp_path / "cloud.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0 255 0 0\n1 0 0 0 255 0\n1 1 0 0 0 255\n0 1 0 255 255 0\n"
        "3 0 1 2\n",
        encoding="utf-8",
    )
    md = loader.load_file(ply)
    assert md.colors is not None and md.colors.shape == (4, 3)
    assert np.allclose(md.colors[0], [1.0, 0.0, 0.0])
    assert np.allclose(md.colors[3], [1.0, 1.0, 0.0])

    # Point-cloud proxy preserves per-vertex colours
    pts = np.column_stack([np.linspace(0, 10, 20), np.zeros(20), np.zeros(20)])
    cols = np.column_stack([np.linspace(0, 1, 20), np.zeros(20), np.ones(20)])
    pc = mesh_mod.MeshData(pts, np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64), "pc", colors=cols)
    px = heavy.proxy(pc, max_tris=5)
    assert px.colors is not None and len(px.colors) == len(px.vertices)
    assert np.allclose(px.colors[0], cols[0])


def test_materials_render_in_lineup_f5_and_orientation_f6(app, tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    import sys
    from PySide6.QtGui import QImage, QPainter

    fake_opengl = SimpleNamespace(GL=_FakeGL())
    monkeypatch.setitem(sys.modules, "OpenGL", fake_opengl)
    monkeypatch.setitem(sys.modules, "OpenGL.GL", fake_opengl.GL)
    monkeypatch.setattr(QPainter, "beginNativePainting", lambda _self: None)
    monkeypatch.setattr(QPainter, "endNativePainting", lambda _self: None)

    obj_uv, _ = _write_quad_obj_with_mtl(tmp_path / "one", kd=(0.2, 0.8, 0.4), alpha=0.5,
                                         with_tex=True, with_vcols=True)
    obj_multi, _ = _write_quad_obj_with_mtl(tmp_path / "multi", multi_mat=True, with_tex=True, with_vcols=False)

    s, _truth, cam, _pts = solved_shot()
    plate_img = np.full((64, 64, 3), 0.75, dtype=np.float32)

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        win.session.adopt(s.project, dirty=False)
        win.set_active_camera(cam.id)
        m = win.view3d_geometry.import_file(str(obj_uv), unit="cm")
        win.session.set_attr(m.id, "culling", "back")

        # --- Prepare Lineup (F5) overlay and View3D (F6 Orientation) with recording renderers ---
        win.reg["env.lineup"].trigger()
        win.viewport._gl_ok = True
        win.viewport._image = plate_img
        lu = win.view3d.lineup.overlay
        r_f5 = _RecordingRenderer(lut=None)
        lu.r = r_f5
        lu.r_ctx = object()
        lu._renderer = lambda: r_f5
        monkeypatch.setattr(win.viewport, "context", lambda: lu.r_ctx)

        w3d = View3DWidget(win.view3d, kind="perspective")
        w3d.resize(640, 360)
        r_f6 = _RecordingRenderer(lut=None)
        w3d.r = r_f6
        w3d._plate_image = lambda _f=None: plate_img

        xf = ViewTransform(1920, 1080)
        xf.resize(640, 360)
        xf.fit()

        img_f5 = QImage(640, 360, QImage.Format_ARGB32)

        def run_f5_and_f6(overlay_mode="wireframe"):
            win.viewport._image = plate_img
            r_f5.calls.clear()
            r_f5.static_calls.clear()
            r_f6.calls.clear()
            r_f6.static_calls.clear()
            win.view3d.set(overlay_mode=overlay_mode, compare="off")
            painter = QPainter(img_f5)
            try:
                win.view3d.plate_overlay(painter, xf, 1)
            finally:
                painter.end()
            dl = scene_draw.build_scene(win.view3d)
            w3d._draw_scene(dl)

        # 1) UV texture + Kd colour (selected mesh must NOT turn Kd orange!) + transparency d=0.5 + per-vertex colours
        #    Imported as 3DE does (transparent): its material renders via GL in every view mode.
        run_f5_and_f6("wireframe")
        for tag, rec in (("F5", r_f5), ("F6", r_f6)):
            assert len(rec.calls) == 1, f"{tag} expected 1 textured draw"
            c = rec.calls[0]
            assert c["mode"] == 3, f"{tag} UV mapping must use GL mode 3 (wrapping + alpha)"
            assert c["rgba"][:3] == pytest.approx((0.2, 0.8, 0.4), abs=0.01)
            assert c["rgba"][3] == pytest.approx(0.5)
            assert c["blend"] is True and c["write_depth"] is False
            assert c["vcol"] is not None and len(c["vcol"]) == len(c["verts"])
            assert c["tuv"] is not None and c["tuv"][0, 1] == pytest.approx(1.0)  # V flipped for top-down image
            # LUT is None -> PNG should NOT be darkened by gamma 2.2
            assert c["uploaded"][0, 0, :3] == pytest.approx([1.0, 0.0, 0.0], abs=0.01)

        # Verify linearize=True when viewer LUT is present
        lut_marker = object()
        win.viewport._lut = lut_marker
        r_f5.lut = lut_marker
        r_f6.lut = lut_marker
        m_mid_tex = tmp_path / "mid.png"
        _write_png(m_mid_tex, np.full((4, 4, 4), [0.5, 0.5, 0.5, 1.0], dtype=np.float32))
        win.session.set_attr(m.id, "uv_map", str(m_mid_tex))
        run_f5_and_f6("shaded")
        for rec in (r_f5, r_f6):
            assert rec.calls[0]["uploaded"][0, 0, 0] == pytest.approx(0.5 ** 2.2, abs=0.02)
        win.viewport._lut = None
        r_f5.lut = None
        r_f6.lut = None

        # 2) Colour + Alpha without texture or per-vertex colours
        win.session.set_attr(m.id, "texture_mapping", "none")
        win.session.set_attr(m.id, "vertex_colors", False)
        run_f5_and_f6("shaded")
        for rec in (r_f5, r_f6):                         # geometry kept on the GPU in both
            shaded = [c for c in rec.static_calls if c["rgba"][3] > 0]      # (0: the hidden line pass)
            assert len(shaded) == 1 and not rec.calls
            assert shaded[0]["rgba"] == pytest.approx((0.2, 0.8, 0.4, 0.5), abs=0.01)
            assert shaded[0]["blend"] is True and shaded[0]["vcol"] is None

        # 3) Per-vertex colours without texture
        win.session.set_attr(m.id, "vertex_colors", True)
        win.session.set_attr(m.id, "alpha", 1.0)
        win.session.set_attr(m.id, "display", "shaded")
        run_f5_and_f6("shaded")
        shaded = [c for c in r_f5.static_calls if c["rgba"][3] > 0]
        assert len(shaded) == 1 and r_f6.calls[0]["mode"] == 0
        for c in (shaded[0], r_f6.calls[0]):
            assert c["vcol"] is not None and c["blend"] is False and c["write_depth"] is True

        # 4) Camera projection texture mapping in F5 and F6
        win.session.set_attr(m.id, "texture_mapping", "camera_projection")
        run_f5_and_f6("shaded")
        for rec in (r_f5, r_f6):
            assert len(rec.calls) == 1
            assert rec.calls[0]["mode"] == 1
            assert rec.calls[0]["tuv"] is not None
            assert np.allclose(rec.calls[0]["uploaded"], plate_img)

        # 5) Multi-material OBJ+MTL (opaque Kd + map_Kd UV + d=0.40 glass, opaque drawn before transparent)
        win.session.remove([m.id])
        mm = win.view3d_geometry.import_file(str(obj_multi), unit="cm")
        assert mm.show_polygons and mm.alpha == pytest.approx(0.32)   # 3DE's import look
        win.session.set_attrs([(mm.id, "display", "shaded"), (mm.id, "alpha", 1.0)])   # solid faces
        run_f5_and_f6("shaded")
        for tag, rec in (("F5", r_f5), ("F6", r_f6)):
            assert len(rec.calls) == 3, f"{tag} multi-material must draw 3 batches"
            modes = [c["mode"] for c in rec.calls]
            alphas = [c["rgba"][3] for c in rec.calls]
            assert modes == [0, 3, 0]                # body_red (opaque Kd), decal_uv (opaque UV), glass_blue (alpha 0.4)
            assert alphas[:2] == [pytest.approx(1.0), pytest.approx(1.0)]
            assert alphas[2] == pytest.approx(0.4)
            assert rec.calls[0]["rgba"][:3] == pytest.approx((0.9, 0.1, 0.1), abs=0.01)
            assert rec.calls[2]["rgba"][:3] == pytest.approx((0.2, 0.5, 0.95), abs=0.01)
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_gl_mesh_shader_source_and_uv_cache_behavior(tmp_path):
    assert "textured == 3" in gl_renderer._MESH_FS
    assert "fract(tc)" in gl_renderer._MESH_FS
    assert "base.a * p.a" in gl_renderer._MESH_FS

    tex = tmp_path / "gray.png"
    _write_png(tex, np.full((2, 2, 4), [0.5, 0.5, 0.5, 0.5], dtype=np.float32))
    cache = {}
    raw = scene_draw.load_uv_texture(cache, str(tex), linearize=False)
    lin = scene_draw.load_uv_texture(cache, str(tex), linearize=True)
    assert raw[0, 0, 0] == pytest.approx(0.5, abs=0.01)
    assert lin[0, 0, 0] == pytest.approx(0.5 ** 2.2, abs=0.02)
    assert lin[0, 0, 3] == pytest.approx(0.5, abs=0.01)   # alpha stays linear
    assert scene_draw.has_alpha_channel(raw) is True
