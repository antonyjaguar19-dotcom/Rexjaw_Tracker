"""3DE's Image Controls window: sections with their own switches, colour
offsets, tone curve, blur, and the tracker seeing the same image."""
import numpy as np
import pytest

from rexjaw.core import image_controls as IC
from rexjaw.core.scene import Camera
from rexjaw.core.track.image import ImageRecipe, to_track_image


def test_curve_text_round_trip_and_identity():
    assert IC.curve_text([[0, 0], [1, 1]]) == ""
    pts = IC.parse_curve("1,1;0,0.1;0.5,0.7")
    assert pts.tolist() == [[0.0, 0.1], [0.5, 0.7], [1.0, 1.0]]               # sorted
    assert IC.parse_curve(IC.curve_text(pts)).tolist() == pts.tolist()
    assert IC.parse_curve("garbage").tolist() == [[0, 0], [1, 1]]
    assert IC.parse_curve("0,-2;1,5").tolist() == [[0, 0], [1, 1]]            # clamped
    assert IC.is_identity(IC.parse_curve(""))


def test_switched_off_sections_are_neutral():
    v = {"ic_gamma": 2.0, "ic_red": 0.3, "ic_sharpen": 1.0, "ic_curve": "0,0;0.5,0.9;1,1",
         "ic_color_on": False, "ic_blur_on": False, "ic_curves_on": False}
    e = IC.effective(v)
    assert e["ic_gamma"] == 1.0 and e["ic_red"] == 0.0 and e["ic_sharpen"] == 0.0 and e["ic_curve"] == ""
    e = IC.effective({**v, "ic_color_on": True, "ic_blur_on": True, "ic_curves_on": True})
    assert e["ic_gamma"] == 2.0 and e["ic_red"] == 0.3 and e["ic_sharpen"] == 1.0 and e["ic_curve"]


def test_color_offsets_and_curve():
    rgb = np.full((1, 1, 3), 0.4, np.float32)
    v = IC.effective({"ic_red": 0.1, "ic_blue": -0.1, "ic_brightness": 0.05})
    out = IC.color(rgb, v)[0, 0]
    assert out == pytest.approx([0.55, 0.45, 0.35], abs=1e-6)
    v = IC.effective({"ic_curves_on": True, "ic_curve": "0,0;0.4,0.8;1,1"})
    assert IC.color(rgb, v)[0, 0] == pytest.approx([0.8, 0.8, 0.8], abs=1e-6)


def test_blur_and_sharpen():
    rgb = np.zeros((5, 5, 3), np.float32)
    rgb[2, 2] = 1.0
    blurred = IC.blur_sharpen(rgb, -1.0)
    assert blurred[2, 2, 0] == pytest.approx(0.2) and blurred[1, 2, 0] == pytest.approx(0.2)
    assert blurred.sum() == pytest.approx(rgb.sum())                            # light kept
    sharp = IC.blur_sharpen(rgb, 1.0)
    assert sharp[2, 2, 0] == pytest.approx(5.0) and sharp[1, 2, 0] == pytest.approx(-1.0)
    assert IC.blur_sharpen(rgb, 0.0) is rgb


def test_tracker_uses_the_controls_and_switches():
    cam = Camera()
    cam.ic_red, cam.ic_brightness = 0.2, 0.1
    rgba = np.full((4, 4, 4), 0.3, np.float32)
    on = to_track_image(rgba, ImageRecipe.for_camera(cam, channel="red"))
    assert on[0, 0] == pytest.approx(0.6, abs=1e-6)
    cam.ic_color_on = False
    off = to_track_image(rgba, ImageRecipe.for_camera(cam, channel="red"))
    assert off[0, 0] == pytest.approx(0.3, abs=1e-6)
    cam.ic_color_on, cam.ic_curves_on, cam.ic_curve = True, True, "0,0;0.6,0.2;1,1"
    assert to_track_image(rgba, ImageRecipe.for_camera(cam, channel="red"))[0, 0] == pytest.approx(0.2, abs=1e-6)


def test_window_as_3de():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QPushButton

    from rexjaw.api import Session
    from rexjaw.ui.image_controls import ImageControlsPanel

    QApplication.instance() or QApplication([])
    s = Session()
    cam = s.add_camera("cam")
    ic = ImageControlsPanel(s)
    ic.set_camera(cam.id)
    switches = [b.text() for b in ic.findChildren(QPushButton) if b.objectName() == "wideToggle"]
    assert switches == ["Image Controls Enabled", "Chroma Key Enabled", "Curves Enabled",
                        "Color Controls Enabled", "Blur/Sharpen Enabled"]
    labels = [r.slider.label for r in ic.rows.values()]
    assert labels[:8] == ["Gamma", "Red", "Green", "Blue", "Brightness", "Contrast", "Saturation", "3x3 Sharpen"]
    assert not ic.pending                                   # every control works
    assert ic.sections["chroma"].switch.isEnabled()
    ic.chroma_sliders["ic_chroma_tol"].committed.emit(0.3)
    assert cam.ic_chroma_tol == pytest.approx(0.3)
    ic.store_preset(2)
    ic.rows["ic_red"].slider.committed.emit(0.4)
    assert ic.recall_preset(2) and cam.ic_red == pytest.approx(0.0)
    # contrast is shown around 0 as in 3DE, stored as a factor
    ic.rows["ic_contrast"].slider.committed.emit(0.25)
    assert cam.ic_contrast == pytest.approx(1.25)
    assert ic.rows["ic_contrast"].slider.value() == pytest.approx(0.25)
    # a section switch and its Reset
    ic.rows["ic_red"].slider.committed.emit(0.3)
    ic.sections["color"].switch.click()
    assert cam.ic_color_on is False
    ic.sections["color"].reset.click()
    assert cam.ic_red == 0.0 and cam.ic_contrast == 1.0 and cam.ic_color_on is False
    # blur: the slider's name follows the side
    ic.rows["ic_sharpen"].slider.moved.emit(-0.5)
    assert ic.rows["ic_sharpen"].slider.label == "3x3 Blur"
    # the tone curve: click adds a point, one undo step
    ic.resize(500, 900)
    ic.show()
    c = ic.curve
    p = c.to_widget(0.5, 0.8)
    for kind in (QMouseEvent.Type.MouseButtonPress, QMouseEvent.Type.MouseButtonRelease):
        e = QMouseEvent(kind, p, p, Qt.LeftButton, Qt.LeftButton if kind == QMouseEvent.Type.MouseButtonPress
                        else Qt.NoButton, Qt.NoModifier)
        (c.mousePressEvent if kind == QMouseEvent.Type.MouseButtonPress else c.mouseReleaseEvent)(e)
    pts = IC.parse_curve(cam.ic_curve)
    assert len(pts) == 3 and pts[1] == pytest.approx([0.5, 0.8], abs=0.02)
    c.selected = 1
    c.delete_selected()
    assert cam.ic_curve == ""
    s.undo()
    assert len(IC.parse_curve(cam.ic_curve)) == 3
    ic.close()
    _ = QPointF
