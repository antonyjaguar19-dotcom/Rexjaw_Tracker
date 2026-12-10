"""3DE's Curve Editor scripts, written for RexJaw: Euler filter, reverse,
export / import of curves, CSV import, show value / tangents, frame grid."""
import numpy as np
import pytest

from rexjaw.core.curves import curve_tools as CT
from rexjaw.core.curves.channels import ChannelData
from rexjaw.core.solve import transforms as T


def test_unwrap_and_single_curve_filter():
    d = ChannelData(np.arange(5), np.array([170.0, 179.0, -178.0, -170.0, 175.0]))
    new = CT.euler_filter(d)
    assert np.allclose(new.values, [170, 179, 182, 190, 175])
    assert CT.euler_filter(ChannelData(np.arange(3), np.array([1.0, 2.0, 3.0]))) is None


@pytest.mark.parametrize("order", ["ZXY", "XYZ", "YXZ"])
def test_euler_filter_keeps_every_rotation_and_removes_flips(order):
    rng = np.random.default_rng(1)
    smooth = np.stack([np.linspace(10, 40, 12), np.linspace(85, 95, 12), np.linspace(-20, 20, 12)], 1)
    flipped = smooth.copy()
    mid = {"x": 0, "y": 1, "z": 2}[order.lower()[1]]
    for i in (4, 5, 9):               # the other Euler solution, plus whole turns
        a = smooth[i] + 180.0
        a[mid] = 180.0 - smooth[i][mid]
        flipped[i] = a + 360.0 * rng.integers(-1, 2, 3)
    for i in range(12):
        assert np.allclose(T.euler_to_matrix(flipped[i], order), T.euler_to_matrix(smooth[i], order), atol=1e-6)
    rx, ry, rz = CT.euler_filter_xyz(np.arange(12), flipped[:, 0], flipped[:, 1], flipped[:, 2], order)
    out = np.stack([rx, ry, rz], 1)
    assert np.allclose(out, smooth + 360.0 * np.round((out - smooth) / 360.0)[0], atol=1e-6)
    assert np.abs(np.diff(out, axis=0)).max() < 20                       # no jumps left
    for i in range(12):
        assert np.allclose(T.euler_to_matrix(out[i], order), T.euler_to_matrix(smooth[i], order), atol=1e-6)


def test_reverse():
    d = ChannelData(np.array([1, 2, 3, 4, 8]), np.array([10.0, 20.0, 30.0, 40.0, 80.0]))
    r = CT.reverse(d, 1, 4)
    assert r.frames.tolist() == [1, 2, 3, 4, 8] and r.values.tolist() == [40, 30, 20, 10, 80]
    r = CT.reverse(d)
    assert r.frames.tolist() == [1, 5, 6, 7, 8] and r.values.tolist() == [80, 40, 30, 20, 10]
    assert CT.reverse(d, 20, 30) is None


def test_text_and_csv():
    d = ChannelData(np.array([1, 2]), np.array([0.5, -1.25]))
    txt = CT.export_text([("Camera 1", "tx", d), ("Camera 1", "focal", d)])
    back = CT.import_text(txt)
    assert [(n, c) for n, c, *_ in back] == [("Camera_1", "tx"), ("Camera_1", "focal")]
    assert back[0][2].tolist() == [1, 2] and back[0][3].tolist() == [0.5, -1.25]
    assert CT.import_text("1 2\n3 4\n")[0][:2] == ("", "")
    f, v = CT.import_csv("frame,value\n3,0.5\n1,0.25\n")
    assert f.tolist() == [1, 3] and v.tolist() == [0.25, 0.5]
    f, v = CT.import_csv("1;2.5\n2;3.5\n")
    assert v.tolist() == [2.5, 3.5]
    with pytest.raises(ValueError):
        CT.import_csv("a,b\n")


def test_curve_editor_entries(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.curves.channels import ChannelRef
    from rexjaw.core.scene import Curve
    from rexjaw.ui.main_window import MainWindow
    from tests.tde_fake import shot

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        cam = p.cameras[0]
        pw = w.panel_windows
        g = pw.graph
        for aid in ("ce.euler", "ce.reverse", "ce.export", "ce.import", "ce.import_csv", "ce.show_value",
                    "ce.show_tangents", "ce.va_grid", "ce.rot_consistent", "ce.pos_consistent"):
            assert w.reg[aid].isEnabled(), aid
        # a flip in rz: Calc > Make Rotation Curves Consistent removes it
        rz = cam.curves["rz"].copy()
        rz.values = rz.values.copy()
        rz.values[5:] += 360.0
        cam.curves["rz"] = rz
        g.view.set_channels([ChannelRef(cam.id, c) for c in ("tx", "rx", "ry", "rz")])
        pw.euler_filter(True)
        assert np.abs(np.diff(cam.curves["rz"].values)).max() < 90
        w.session.undo()
        assert cam.curves["rz"].values[5] - cam.curves["rz"].values[4] > 300
        tx0 = cam.curves["tx"].values.copy()
        assert pw.position_consistent() == len(tx0)               # a solved shot is already consistent
        assert np.allclose(cam.curves["tx"].values, tx0, atol=1e-3)
        w.session.undo()
        # export, reverse, import back
        g.view.set_channels([ChannelRef(cam.id, "tx")])
        path = tmp_path / "c.txt"
        assert pw.export_curves(str(path)) == 1
        tx = cam.curves["tx"].values.copy()
        f0, f1 = int(cam.curves["tx"].frames[0]), int(cam.curves["tx"].frames[-1])
        pw.reverse_curves(f0, f1)
        assert np.allclose(cam.curves["tx"].values, tx[::-1])
        g.view.set_channels([ChannelRef(cam.id, "tx")])          # (the list is rebuilt after an edit)
        pw.import_curves(str(path))
        assert np.allclose(cam.curves["tx"].values, tx)
        csv = tmp_path / "c.csv"
        csv.write_text("frame,value\n1,5\n2,6\n")
        g.view.set_channels([ChannelRef(cam.id, "tx")])
        pw.import_csv(str(csv))
        assert cam.curves["tx"].frames.tolist() == [1, 2] and cam.curves["tx"].values.tolist() == [5, 6]
        assert isinstance(cam.curves["tx"], Curve)
        # view flags
        g.view.set_channels([ChannelRef(cam.id, "tx")])
        w.reg["ce.show_tangents"].trigger()
        assert g.view.show_tangents is False
        w.reg["ce.show_value"].trigger()
        assert g.view.show_value is True
        g.view.resize(400, 300)
        g.view.grab()                                                   # paints the values
        pw.frame_grid()
        assert g.view.x0 < cam.first_frame and g.view.x1 > cam.last_frame
        # Patch CVs, Edit Curve Keys, raw / filtered curves, sync
        for aid in ("ce.patch", "ce.edit_keys", "ce.rotpos_raw", "ce.rotpos_filtered", "ce.sync", "ce.zoom_calc",
                    "ce.zoom_classic", "ce.zoom_consistent", "ob.copy_ref"):
            assert w.reg[aid].isEnabled(), aid
        ref = ChannelRef(cam.id, "ty")
        g.view.set_channels([ref])
        f2 = int(cam.curves["ty"].frames[2])
        g.view.selected = {ref: {f2}}
        g.edit_keys({ref: {f2: 123.0}})
        assert cam.curves["ty"].evaluate(float(f2)) == 123.0
        g.view.set_channels([ref])
        g.view.selected = {ref: {f2}}
        g.patch_cvs()
        assert abs(cam.curves["ty"].evaluate(float(f2)) - 123.0) > 1.0
        cam.curves["raw:tx"] = cam.curves["tx"].copy()
        g.tree.rebuild()
        w.reg["ce.rotpos_raw"].trigger()
        assert not g.tree.show_raw
        w.reg["ce.sync"].trigger()
        assert g.tree.follow.isChecked() == w.reg["ce.sync"].isChecked()
        # Create Dynamic Distortion Keys: a focal-driven table baked into per-frame keys
        w.set_active_camera(cam.id)
        lens = p.find(cam.lens_id)
        k = next(iter(lens.distortion))
        lens.dynamic = {k: {"by": "focal", "focal": [20.0, 30.0], "values": [-0.1, 0.0]}}
        assert w.reg["ce.dyn_keys"].isEnabled()
        pw.dynamic_keys()
        assert f"dist:{k}" in lens.curves and len(lens.curves[f"dist:{k}"]) > 1
    finally:
        w.session.undo_stack.set_clean()
        w.close()


@pytest.mark.parametrize("which", ["camera", "object"])
def test_make_position_curves_consistent(which):
    from rexjaw.core.curves.consistent import position_consistent_cmds
    from tests.tde_fake import shot

    s = shot(object_group=True, mesh=False, distortion=True)
    p = s.project
    cam = p.cameras[0]
    g = next(x for x in p.groups if x.kind == which)
    node = cam if which == "camera" else g
    truth = {c: node.curves[c].copy() for c in ("tx", "ty", "tz", "rx", "ry", "rz")}
    rng = np.random.default_rng(3)
    for c in ("tx", "ty", "tz"):
        cur = node.curves[c].copy()
        cur.values = cur.values + rng.normal(0, 2.0, len(cur.values))
        node.curves[c] = cur
    cmds, n = position_consistent_cmds(p, cam, g)
    s.batch("pos", cmds)
    assert n == len(truth["tx"].frames)
    for c in ("tx", "ty", "tz"):
        assert np.allclose(node.curves[c].values, truth[c].values, atol=1e-3), c
    for c in ("rx", "ry", "rz"):
        assert np.array_equal(node.curves[c].values, truth[c].values)


def test_patch_cvs_and_edit_keys():
    import numpy as np

    from rexjaw.core.curves import keys as K
    from rexjaw.core.curves.channels import ChannelData

    f = np.arange(10)
    v = (f.astype(float) - 4) ** 2
    d = ChannelData(f, v.copy())
    d.values[4] = 50.0                                       # a spike
    out = K.patch(d, {4})
    assert abs(out.values[4] - 0.0) < 1e-9                   # the parabola through its neighbours
    assert np.allclose(np.delete(out.values, 4), np.delete(v, 4))
    out = K.patch(d, {0})                                    # an end key: held at the nearest
    assert out.values[0] == d.values[1]
    e = K.set_key_values(d, {2: 7.0, 99: 1.0})
    assert e.values[2] == 7.0 and len(e) == len(d)


def test_frame_to_reference_camera():
    from rexjaw.core import browser_edit as BE
    from tests.tde_fake import shot

    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    f = cam.first_frame + 2
    cmds, new = BE.frame_to_reference(p, cam.id, f, "C:/plates/x.0003.exr")
    s.batch("ref", cmds)
    assert new.kind == "reference" and new.first_frame == new.last_frame == 1
    assert new.footage.endswith("x.0003.exr")
    pt = next(q for q in p.points() if cam.id in q.tracks and q.tracks[cam.id].at(f) is not None)
    assert pt.tracks[new.id].at(1) == pt.tracks[cam.id].at(f)
    for ch, c in cam.curves.items():
        if len(c):
            assert abs(new.curves[ch].evaluate(1.0) - c.evaluate(float(f))) < 1e-9
