"""Phase 9 geometry core: primitives, file import, ray casting, meshes from points, transforms."""
from pathlib import Path

import numpy as np
import pytest

from rexjaw.api import Session
from rexjaw.core.geometry import build, io_fbx, io_obj, raycast, xform
from rexjaw.core.geometry.loader import mesh_data, read_file
from rexjaw.core.geometry.mesh import make_primitive
from rexjaw.core.scene import Curve

DATA = Path(__file__).parent / "phase9_data"


def test_primitives_shapes():
    cube = make_primitive("cube", {"size_x": 2, "size_y": 4, "size_z": 6})
    assert cube.vertices.shape == (8, 3) and len(cube.tris) == 12 and len(cube.edges) == 12
    assert np.allclose(cube.vertices[6], (1, 2, 3)) and np.allclose(cube.vertices[0], (-1, -2, -3))
    plane = make_primitive("plane", {"width": 10, "depth": 20, "divisions": 2})
    assert plane.vertices.shape == (9, 3) and len(plane.tris) == 8 and len(plane.edges) == 12
    n = plane.vertex_normals()
    assert np.allclose(n, (0, 1, 0))
    cyl = make_primitive("cylinder", {"segments": 8})
    assert cyl.vertices.shape == (16, 3)
    sph = make_primitive("sphere", {"radius": 3, "segments": 8, "rings": 4})
    assert np.allclose(np.linalg.norm(sph.vertices, axis=1), 3)
    with pytest.raises(ValueError):
        make_primitive("torus")


def test_obj_and_ascii_fbx_roundtrip(tmp_path):
    cube = make_primitive("cube")
    quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5]]
    io_obj.write_obj(tmp_path / "c.obj", cube, quads)
    m = io_obj.read_obj(tmp_path / "c.obj")
    assert np.allclose(m.vertices, cube.vertices) and len(m.edges) == 12 and len(m.tris) == 12
    io_fbx.write_fbx_ascii(tmp_path / "c.fbx", cube, quads)
    f = read_file(tmp_path / "c.fbx")
    assert np.allclose(f.vertices, cube.vertices) and len(f.edges) == 12


@pytest.mark.parametrize("name,scale", [("cube.abc", 1.0), ("cube_bin.fbx", 100.0)])
def test_blender_exported_files(name, scale):
    # Blender cube (size 2) at Blender location (1, 2, 3), Z-up -> Y-up (1, 3, -2).
    m = read_file(DATA / name)
    assert m.vertices.shape == (8, 3) and len(m.tris) == 12 and len(m.edges) == 12
    lo, hi = m.bounds
    assert np.allclose((lo + hi) / 2, np.array([1, 3, -2]) * scale, atol=1e-4 * scale)
    assert np.allclose(hi - lo, 2 * scale, atol=1e-4 * scale)


def test_raycast_and_closest_point():
    cube = make_primitive("cube", {"size_x": 2, "size_y": 2, "size_z": 2})
    tris = cube.triangles()
    hit = raycast.ray_triangles([0, 0, 10], [0, 0, -1], tris)
    assert hit is not None and hit.t == pytest.approx(9) and np.allclose(hit.point, (0, 0, 1))
    assert raycast.ray_triangles([5, 5, 10], [0, 0, -1], tris) is None
    p, _k, _w, d = raycast.closest_point_triangles([0.2, 0.3, 4], tris)
    assert np.allclose(p, (0.2, 0.3, 1)) and d == pytest.approx(3)
    p, _k, _w, d = raycast.closest_point_triangles([3, 3, 3], tris)
    assert np.allclose(p, (1, 1, 1))


def test_mesh_from_points_follows_points():
    s = Session()
    g = s.add_group("camera")
    rng = np.random.default_rng(1)
    ids = []
    for x, z in rng.uniform(-50, 50, (12, 2)):
        p = s.add_point(g.id)
        p.pos, p.solved = (float(x), 0.1 * float(x), float(z)), True
        ids.append(p.id)
    m = s.add_mesh(build.source_for(ids))
    md = mesh_data(s.project, m)
    assert len(md.vertices) == 12 and len(md.tris) >= 8
    assert np.allclose(md.vertex_normals() @ np.array([0, 1, 0]) > 0.9, True)


def test_camera_view_matches_solver_synthetic():
    from rexjaw.core.solve import synthetic as syn

    cam = syn.SynthCamera("Main", np.arange(1, 11), syn.free_move(10), focal=lambda s: 40.0)
    pts = syn.box_points(np.random.default_rng(0), 20)
    s, _truth = syn.build([cam], [syn.SynthGroup("camera", pts)], noise=0.0)
    node = s.project.cameras[0]
    for f in range(1, 11):
        C, ang = cam.pose(f)
        for ch, v in zip(("tx", "ty", "tz", "rx", "ry", "rz"), list(C) + list(ang)):
            c = node.curves.get(ch) or Curve()
            node.curves[ch] = Curve(list(c.frames) + [f], list(c.values) + [v])
    for f in (1, 5, 10):
        view = xform.camera_view(s.project, node, f)
        uv, front = view.project(pts)
        ref, _z = syn.project_point(cam, f, pts)
        assert front.all() and np.abs(uv - ref).max() < 1e-9
        o, d = view.ray(uv[:3])
        X = o + d * np.linalg.norm(pts[:3] - o, axis=1)[:, None]
        assert np.abs(X - pts[:3]).max() < 1e-6
