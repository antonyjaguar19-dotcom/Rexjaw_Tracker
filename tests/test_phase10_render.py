"""Phase 10 plate renders.

Gate: the undistorted plate equals the STMap-based remap of the same frame
within 1e-3.
"""
import numpy as np
import pytest

from rexjaw.core.export.demo import solved_shot
from rexjaw.core.render.jobs import Cancelled, RenderSettings, make_job
from rexjaw.core.render.sampling import read_image, read_plate, sample

LENS = {"Distortion - Degree 2": 0.08, "Quartic Distortion - Degree 4": 0.01}


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rshot")
    return solved_shot(folder, n_frames=4, lens_model="radial_standard_deg4", distortion=LENS), folder


def test_gate_ud_plate_equals_stmap_remap(shot, tmp_path):
    from rexjaw.core.lens.stmap import read_stmap, st_to_pixels

    s, _ = shot
    cam = s.project.cameras[0]
    ud = make_job("ud", s.project, RenderSettings(output=str(tmp_path / "ud.####.exr"), first=1002, last=1002,
                                                 half=False)).run()
    st = make_job("stmap", s.project, RenderSettings(output=str(tmp_path / "st"), first=1002, last=1002,
                                                    stmap_base="cam")).run()
    assert ud.box == st.box and ud.box[0] < 0          # barrel lens: overscan
    img = read_image(ud.files[0])
    x0, y0, x1, y1 = ud.box
    assert img.shape[:2] == (y1 - y0, x1 - x0)
    stmap = read_stmap(next(f for f in st.files if "undistort" in f))
    src = st_to_pixels(stmap, cam.width, cam.height)
    remap = sample(read_plate(cam, 1002), src, "bilinear")
    remap[(stmap == -1.0).all(-1)] = 0.0     # no source (outside the lens domain)
    err = float(np.abs(remap - img).max())
    print("UD vs STMap remap max abs difference", err)
    assert err < 1e-3


def test_redistort_returns_ud_render_to_the_plate(shot, tmp_path):
    s, _ = shot
    cam = s.project.cameras[0]
    ud = make_job("ud", s.project, RenderSettings(output=str(tmp_path / "ud.####.exr"), first=1001, last=1001,
                                                 half=False)).run()
    rd = make_job("redistort", s.project, RenderSettings(output=str(tmp_path / "rd.####.exr"), first=1001,
                                                        last=1001, input=str(tmp_path / "ud.####.exr"),
                                                        half=False)).run()
    back = read_image(rd.files[0])
    plate = read_plate(cam, 1001)
    assert back.shape == plate.shape
    assert float(np.median(np.abs(back - plate))) < 1e-3
    assert float(np.abs(back - plate).mean()) < 0.03       # checker edges are resampled twice


@pytest.mark.parametrize("filt", ["nearest", "bicubic", "lanczos"])
def test_filters_and_8bit_output(shot, tmp_path, filt):
    s, _ = shot
    r = make_job("ud", s.project, RenderSettings(output=str(tmp_path / f"ud_{filt}.####.png"), first=1001,
                                                last=1001, filter=filt, overscan=False)).run()
    img = read_image(r.files[0])
    assert img.shape[:2] == (180, 320) and img.max() > 0.1


def test_overlay_playblast_movie_and_cancel(shot, tmp_path):
    s, _ = shot
    o = make_job("overlay", s.project, RenderSettings(output=str(tmp_path / "ov.####.png"), movie=True)).run()
    assert len([f for f in o.files if f.endswith(".png")]) == 4
    mov = [f for f in o.files if f.endswith(".mov")]
    assert mov or "image sequence only" in " ".join(o.notes)
    plain = make_job("overlay", s.project, RenderSettings(output=str(tmp_path / "pl.####.png"), wireframe=False,
                                                         cones=False, points=False, first=1001, last=1001)).run()
    a, b = read_image(o.files[0]), read_image(plain.files[0])
    assert float(np.abs(a - b).max()) > 0.2                 # wireframe and cones were drawn
    pb = make_job("playblast", s.project, RenderSettings(output=str(tmp_path / "pb.####.jpg"), first=1001,
                                                        last=1001, shot_name="sh010")).run()
    c = read_image(pb.files[0])
    assert float(np.abs(c[:20, :60, :3] - b[:20, :60, :3]).max()) > 0.2   # burn-in top-left
    calls = []
    with pytest.raises(Cancelled):
        make_job("ud", s.project, RenderSettings(output=str(tmp_path / "c.####.exr"))).run(
            progress=lambda f, t: calls.append(f), cancel=lambda: len(calls) >= 2)
    assert len(calls) == 2
