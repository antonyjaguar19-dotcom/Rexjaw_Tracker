"""Lineup: a model's own display setting wins over the view's display mode (3DE: Show Polygons)."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rexjaw.core.scene import Mesh  # noqa: E402
from rexjaw.ui.extensions.view3d_lineup import _polygons_shown  # noqa: E402


def test_wireframe_model_draws_no_polygons_even_with_colors_or_texture():
    m = Mesh(name="box", source="primitive:cube", display="wireframe")
    assert not _polygons_shown(m)
    m.vertex_colors = True
    m.texture_mapping = "uv"
    assert not _polygons_shown(m)


def test_shaded_and_transparent_models_draw_polygons_unless_show_polygons_is_off():
    for display in ("shaded", "transparent"):
        m = Mesh(name="box", source="primitive:cube", display=display)
        assert _polygons_shown(m)
        m.show_polygons = False
        assert not _polygons_shown(m)


def test_new_models_take_3de_default_look():
    """3DE draws a new or imported model with Show Lines and Show Polygons on, in
    (0.22, 0.45, 0.65) at alpha 0.32: lines over a faint fill, not a solid mesh."""
    from rexjaw.api import Session

    s = Session()
    m = s.add_mesh("primitive:cube")
    assert (m.display, m.alpha, m.color) == ("transparent", pytest.approx(0.32), "#3873a6")
    assert m.show_lines and m.show_polygons
    solid = s.add_mesh("primitive:cube", display="shaded", alpha=1.0)
    assert solid.display == "shaded"


def test_orientation_view_draws_no_faces_on_a_wireframe_model():
    import inspect

    from rexjaw.ui.view3d import widget3d

    src = inspect.getsource(widget3d.View3DWidget._draw_scene)
    # faces only for shaded / transparent models (or the camera projection view), never
    # because a wireframe model carries colours, a texture or materials
    assert 'proj_view is not None or m.display in ("shaded", "transparent"))' in src
