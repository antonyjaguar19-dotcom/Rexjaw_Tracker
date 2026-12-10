"""Heavy models (lidar scans): fast readers, picking tables and display proxies
give the same answers as the plain whole-model code."""
import numpy as np
import pytest

from rexjaw.core.geometry import extract, heavy, io_obj, io_scan, loader, raycast
from rexjaw.core.geometry.mesh import MeshData


def _terrain(n=60, quads=True):
    x, z = np.meshgrid(np.linspace(-50, 50, n), np.linspace(-50, 50, n))
    y = 3 * np.sin(x / 7) * np.cos(z / 9)
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    i = np.arange(n * n).reshape(n, n)
    q = np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]
    return V, q


@pytest.fixture()
def small_chunks(monkeypatch):
    """Tiny chunks and a low heavy limit, so a small model takes the heavy paths."""
    monkeypatch.setattr(heavy, "CHUNK", 64)
    monkeypatch.setattr(heavy, "HEAVY_TRIS", 100)


def test_fast_obj_matches_the_plain_reader(tmp_path):
    V, q = _terrain(30)
    f = tmp_path / "scan.obj"
    lines = [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in V]
    lines += [f"f {a+1}/{a+1}/1 {b+1}//2 {c+1} {d+1}" for a, b, c, d in q[:-5]]
    lines += [f"f {a+1} {b+1} {c+1}" for a, b, c, _d in q[-5:]]          # mixed corner counts
    f.write_text("\n".join(["# scan", "vn 0 1 0"] + lines) + "\n")
    a, b = io_scan.read_obj_fast(f), io_obj.read_obj(f)
    assert np.allclose(a.vertices, b.vertices) and np.array_equal(a.edges, b.edges)
    assert {tuple(t) for t in a.tris} == {tuple(t) for t in b.tris}
    (tmp_path / "neg.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n")
    assert io_scan.read_obj_fast(tmp_path / "neg.obj") is None          # the plain reader takes it


def test_ply_binary_ascii_and_points(tmp_path):
    V, q = _terrain(10)
    T = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\n"
            f"property float y\nproperty float z\nproperty uchar red\nelement face {len(T)}\n"
            "property list uchar int vertex_indices\nend_header\n").encode()
    vd = np.zeros(len(V), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1")])
    vd["x"], vd["y"], vd["z"] = V.T
    fd = np.zeros(len(T), [("n", "u1"), ("i", "<i4", (3,))])
    fd["n"], fd["i"] = 3, T
    (tmp_path / "b.ply").write_bytes(head + vd.tobytes() + fd.tobytes())
    m = io_scan.read_ply(tmp_path / "b.ply")
    assert np.allclose(m.vertices, V, atol=1e-4) and np.array_equal(m.tris, T)
    txt = ["ply", "format ascii 1.0", f"element vertex {len(V)}", "property float x", "property float y",
           "property float z", "element face 1", "property list uchar int vertex_indices", "end_header"]
    txt += [f"{a} {b} {c}" for a, b, c in V] + ["4 0 1 11 10"]
    (tmp_path / "a.ply").write_text("\n".join(txt) + "\n")
    m = io_scan.read_ply(tmp_path / "a.ply")
    assert len(m.tris) == 2 and len(m.edges) == 4
    (tmp_path / "c.xyz").write_text("\n".join(f"{a} {b} {c} 255 0 0" for a, b, c in V))
    pc = loader.read_file(tmp_path / "c.xyz")
    assert len(pc.vertices) == len(V) and not len(pc.tris)


def test_disk_cache_reopens_the_same_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(loader, "DISK_CACHE_MB", 0)
    V, q = _terrain(12)
    f = tmp_path / "s.obj"
    f.write_text("\n".join([f"v {a} {b} {c}" for a, b, c in V] + [f"f {a+1} {b+1} {c+1} {d+1}" for a, b, c, d in q]))
    a = loader.load_file(f)
    loader._cache.clear()
    assert list((tmp_path / "cfg" / "mesh_cache").glob("*.npz"))
    b = loader.load_file(f)
    assert a is not b and np.array_equal(a.tris, b.tris) and np.allclose(a.vertices, b.vertices)


def test_faces_rays_vertices_and_closest_match_the_whole_model(small_chunks):
    V, q = _terrain(40)
    md = io_scan.from_faces(V, [q])
    assert heavy.is_heavy(md)
    # polygons: each quad is two triangles
    for t in (0, 101, 777):
        assert len(heavy.face_triangles(md, t)) == 2
    assert len(extract.face_vertices(md, 5)) == 4
    W = np.eye(4)
    W[:3, :3] = np.diag([2.0, 1.0, 0.5])
    W[:3, 3] = (10, -4, 3)
    rng = np.random.default_rng(1)
    Vw = V @ W[:3, :3].T + W[:3, 3]
    for _ in range(25):
        o = np.array([rng.uniform(-80, 100), 40.0, rng.uniform(-20, 30)])
        d = np.array([rng.normal(0, 0.3), -1.0, rng.normal(0, 0.3)])
        a, b = raycast.ray_triangles(o, d, Vw[md.tris]), heavy.ray_hit(md, W, o, d)
        assert (a is None) == (b is None)
        if a is not None:
            assert abs(a.t - b.t) < 1e-9 and np.allclose(a.point, b.point)
        x = Vw[rng.integers(len(Vw))] + rng.normal(0, 3, 3)
        pa, _k, _w, _d = raycast.closest_point_triangles(x, Vw[md.tris])
        assert np.allclose(heavy.closest_point(md, W, x)[0], pa)
    # screen picking: an orthographic "camera" looking down
    to_screen = (lambda P: (P[:, [0, 2]] * 4.0, np.ones(len(P), bool)))
    px = Vw[:, [0, 2]] * 4.0
    for k in rng.integers(0, len(V), 20):
        at = px[k] + rng.normal(0, 1.5, 2)
        want = int(np.argmin(np.linalg.norm(px - at, axis=1)))
        assert heavy.nearest_vertex(md, W, to_screen, at, 10.0)[0] == want


def test_proxy_is_lighter_and_on_the_scan():
    V, q = _terrain(120)
    md = io_scan.from_faces(V, [q])
    px = heavy.proxy(md, 2000)
    assert len(px.tris) <= 2500 and len(px.tris) > 300
    src = heavy.proxy_source(md, px)
    assert np.allclose(px.vertices, md.vertices[src])          # every proxy vertex is a scan vertex
    assert heavy.proxy(md, 2000) is px                         # kept
    assert heavy.proxy(md, 10 ** 7) is md                      # light enough: the model itself
    cloud = MeshData(V, md.tris[:0], md.edges[:0])
    assert len(heavy.proxy(cloud, 1000).vertices) <= 1000
