"""Attribute editor: every value of the selected nodes, built from their AttrSpecs.

As in 3DE, tabs along the bottom pick what it shows: Project, Camera, Point
Group, Point, 3D Model, Lens. Selecting something brings its tab to the front;
clicking a tab shows the last thing of that kind that was selected (or the
current camera, its lens, ...) without changing the selection."""
from __future__ import annotations

import logging
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.scene import AttrSpec, Node
from rexjaw.ui import theme
from rexjaw.ui.fields import Typed, wheel_scrolls
from rexjaw.ui.fold import head_icon

log = logging.getLogger("rexjaw.ui")

_BIG = 1e9

# (node kind, tab label), in 3DE's order
TABS: tuple[tuple[str, str], ...] = (("project", "Project"), ("camera", "Camera"), ("group", "Point Group"),
                                     ("point", "Point"), ("mesh", "3D Model"), ("lens", "Lens"))
LABEL_WIDTH = 190      # the label column, the same in every section
MIN_LABEL_WIDTH = 110  # ... and no narrower than this when the editor is narrow
MIN_FIELD_WIDTH = 36
VALUE_WIDTH = 244      # what three values in a row (Position XYZ) take beside the labels
COMBO_WIDTH = 230      # 3DE's choice menus are short, not as wide as the editor

# 3DE's sections and names for RexJaw's attributes: kind -> attr -> (section, label).
# "General" is the first section, named after the tab ("Point Group").
NAMES_3DE: dict[str, dict[str, tuple[str, str]]] = {
    "project": {"units": ("General", "Scene Units")},
    "point": {
        "color": ("General", "Color"),
        "passive": ("3D Calculation", "Calculation"),
        "survey": ("3D Calculation", "Survey Type"),
        "survey_pos": ("3D Calculation", "Position XYZ"),
        "survey_weight": ("3D Calculation", "Approx. Survey Weight"),
        "survey_source": ("3D Calculation", "Survey Source"),
        "pos": ("Calculated Result", "Position XYZ"),
        "solved": ("Calculated Result", "Calculated"),
        "error_px": ("Calculated Result", "Average Deviation"),
    },
    "group": {
        "kind": ("General", "Point Group Type"),
        "camera_id": ("General", "Camera"),
        "pivot_pos": ("Pivot Point", "Position XYZ"),
        "pivot_rot": ("Pivot Point", "Rotation XYZ"),
        "rotation_order": ("Pivot Point", "Rotation Order"),
        "pivot_parent_id": ("Pivot Point", "Parent Point Group"),
        "solve_channels": ("Pivot Point", "Calculated Channels"),
    },
    "mesh": {
        "source": ("General", "Model File"),
        "color": ("General", "Color"),
        "translate": ("Position", "Position XYZ"),
        "rotate": ("Position", "Rotation XYZ"),
        "scale": ("Position", "Scale XYZ"),
        "group_id": ("Position", "Point Group"),
    },
}
# what 3DE writes in its choice menus
CHOICES_3DE: dict[str, dict[str, str]] = {
    "survey": {"free": "Survey Free", "approximate": "Approximately Surveyed", "exact": "Exactly Surveyed",
               "lineup": "Lineup Only"},
    "kind": {"camera": "Camera", "object": "Object", "mocap": "Mocap", "sequence": "Sequence",
             "reference": "Reference"},
    "camera.proxy": {"off": "Main", "1:2": "Proxy 1:2", "1:4": "Proxy 1:4", "1:8": "Proxy 1:8"},
    "proxy": {"off": "Off", "1:2": "Proxy 1:2", "1:4": "Proxy 1:4", "1:8": "Proxy 1:8",
              "bounding_box": "Bounding Box", "points": "Points Only"},
    "image_type": {"auto": "Noninterlace", "openexr": "OpenEXR", "dpx": "DPX", "cineon": "Cineon", "tiff": "TIFF",
                   "jpeg": "JPEG", "png": "PNG", "sxr": "SXR"},
    "exr_import": {"display_window": "Display Window", "data_window": "Data Window"},
    "sxr_import": {"left": "Left Eye", "right": "Right Eye"},
    "focal_mode": {"from_lens": "Use From Lens", "fixed": "Fixed", "animated": "Dynamic"},
    "focus_mode": {"from_lens": "Use From Lens", "fixed": "Fixed", "animated": "Dynamic"},
    "snap_mode": {"corner": "Corner Snapping", "edge": "Edge Snapping", "off": "No Snapping"},
    "pos_constraint": {"none": "No Constraint", "fixed": "Fixed Camera Position", "nodal": "Nodal Pan",
                       "line": "Camera on Line", "plane": "Camera on Plane"},
    "constraint_axis": {"x": "X Axis", "y": "Y Axis", "z": "Z Axis"},
    "sync_mode": {"independent": "Independent", "primary": "Primary", "secondary": "Secondary"},
    "sync_constraints": {"none": "None", "position": "Position", "rotation": "Rotation",
                         "position_rotation": "Position & Rotation"},
    "stereo_mode": {"mono": "Mono", "primary": "Primary Camera", "secondary": "Secondary Camera"},
    "stereo_policy": {"parallel": "Parallel", "converged": "Converged", "free": "Free"},
    "stereo_side": {"left": "Left", "right": "Right"},
    "mask_type": {"auto": "Automatic", "alpha": "Alpha Channel", "luma": "Luminance"},
    "ic_enabled": {"on": "Enabled", "off": "As Is"},
    "color3d": {"same": "Same as 2D Color", "white": "White", "red": "Red", "green": "Green", "blue": "Blue",
                "yellow": "Yellow"},
    "triangulation": {"default": "Allow Point to be Triangulated Only", "loose": "Force Full Point Calculation",
                      "strict": "Strict (RexJaw)"},
    "valid_mode": {"inside_fov": "Inside FOV Only", "inside_frame": "Inside Frame Only", "always": "Always"},
    "~w_mode": {"static": "Static", "quality": "Calc Automatic"},
    "overall_motion": {"off": "Don't Extract Overall Motion", "three_points": "Extract Overall Motion Manually"},
    "texture_mapping": {"none": "None", "uv": "UV Coordinates", "camera_projection": "Camera Projection"},
    "culling": {"off": "Off", "back": "Back Faces", "front": "Front Faces"},
    "dynamic_mode": {"off": "Off", "focal": "Focal Length", "focus": "Focus Distance",
                     "focal_focus": "Focal Length & Focus"},
    "grid_color": {c: c.title() for c in ("white", "red", "green", "blue", "yellow", "black")},
    "~ts_mode": {"pattern": "Pattern", "marker": "Marker", "corner": "Corner"},
    "~ts_direction": {"forward": "Forward Only", "backward": "Backward Only", "both": "Forward & Backward"},
    "~ts_blur": {"none": "Disabled", "low": "3x3 Pixel", "medium": "5x5 Pixel", "high": "7x7 Pixel (RexJaw)"},
    "~ts_template": {"every": "Previous Frame", "fixed": "Previous Keyframe", "drift": "Automatic Refresh (RexJaw)"},
    "~pf_mode": {"off": "Off", "smooth": "Smoothing", "fourier": "Smoothing-Fourier", "median": "Median (RexJaw)"},
}
# on/off attributes 3DE shows as a two-entry menu: (off text, on text)
BOOL_MENUS = {("point", "passive"): ("Active - Calculate All", "Passive - Don't Calculate")}
# 3DE's sections and rows of every tab, in its order: kind -> ((section, rows), ...).
# A row is (3DE label, attribute | None[, look]): None is a row RexJaw has not got
# yet, shown greyed ("Not in RexJaw yet"); look "chk" / "menu" / "btn" draws it as
# 3DE does (a toggle, a choice menu, a button such as "Near Point..."). "-" is the
# line after which a section lists RexJaw's own rows (3DE label None: RexJaw's
# label). The footage's row has 3DE's Browse... button for a label. A section with no RexJaw row
# starts folded. RexJaw attributes listed nowhere come after, in their own sections.
_C, _M, _B = "chk", "menu", "btn"
LAYOUT_3DE: dict[str, tuple] = {
    "project": (
        ("Calculation Settings", (("Point Finetuning", "point_finetune"), ("Minimum End Finetuning", "min_end_finetune"),
                                  ("Maximum End Finetuning", "max_end_finetune"),
                                  ("Max. Zoom Curve End Finetuning", "zoom_end_finetune"))),
        ("3D Rendering Settings", (("Grid Size", "grid_size"), ("Near Clipping Plane (F1/F5)", "clip_near_lineup"),
                                   ("Far Clipping Plane (F1/F5)", "clip_far_lineup"),
                                   ("Near Clipping Plane (F6)", "clip_near_3d"),
                                   ("Far Clipping Plane (F6)", "clip_far_3d"),
                                   ("Motionblur Rendering Samples", "mblur_samples"),
                                   ("Line Rendering Width", "line_width"),
                                   ("Show Vertical Horizon Lines", "horizon_lines", _C),
                                   ("Show Horizon Crosses", "horizon_crosses", _C))),
    ),
    "camera": (
        ("Camera", (("Camera Enabled", "enabled", _C), ("Identifier", "name"), ("Camera Type", "kind"),
                    ("Weight", "weight"), ("Frame Range Calculation", "calc_range_on", _C),
                    ("Frame Range", "~calc_range"))),
        ("Live Action Footage", (("Proxy Footage", "proxy", _M), ("Browse...", "footage"),
                                 ("Pattern", "footage_pattern"), ("Start", ("first_frame", "last_frame", "frame_step")),
                                 ("First Frame is Frame", "~first_is"),
                                 ("Rate FPS", "fps"), ("Shutter Angle", "shutter_angle"),
                                 ("Image Type", "image_type", _M), ("OpenEXR Import", "exr_import", _M),
                                 ("SXR Import", "sxr_import", _M),
                                 ("Resolution", "~resolution"))),
        ("8 Bit Color Conversion", (("Black/White", "bw_points"), ("Gamma", "gamma_8bit"), ("Softclip", "softclip"))),
        ("Long-Lat Conversion", (("Long-Lat Conversion", "llc_enabled", _C), ("Resolution", "llc_resolution"),
                                 ("Horizontal Angle (Focal Length)", "llc_hangle"))),
        ("Lens", (("Lens...", "lens_id"), ("Focal Length", ("focal_mode", "~focal_now"), _M),
                  ("Focus Distance", ("focus_mode", "~focus_now"), _M))),
        ("Distortion Grid", (("Grid Color", "grid_color", _M), ("Number of Columns", "grid_columns"),
                             ("Number of Rows", "grid_rows"), ("Matrix Snapping Mode", "snap_mode", _M),
                             ("Snapping Noise Limit", "snap_noise"))),
        ("Camera Constraints", (("Positional Camera Constraint", "pos_constraint", _M),
                                ("Constraint Orientation", "constraint_axis", _M),
                                ("Force Camera Path to Y", "force_path_y", _C),
                                ("Lock X Position Channel", "lock_tx", _C), ("Lock Y Position Channel", "lock_ty", _C),
                                ("Lock Z Position Channel", "lock_tz", _C), ("Lock X Rotation Channel", "lock_rx", _C),
                                ("Lock Y Rotation Channel", "lock_ry", _C),
                                ("Lock Z Rotation Channel", "lock_rz", _C))),
        ("Autotracking Settings", (("Active Points/Frame", "at_points"), ("Minimum Track Length", "at_min_length"),
                                   ("Search Interval", "at_interval"), ("Search Area Size (%)", "at_search_pct"),
                                   ("Pattern Size (%)", "at_pattern_pct"), ("Minimum Distance (%)", "at_min_dist_pct"),
                                   ("Tracking Sensitivity", "at_sensitivity"),
                                   ("Compensate Luminance Changes", "at_luma", _C))),
        ("Autotracking Masks", (("Spline Mask Enabled", "spline_mask_on", _C),
                                ("Invert Spline Mask", "spline_mask_invert", _C),
                                ("Image Mask Enabled", "image_mask_on", _C),
                                ("Invert Image Mask", "image_mask_invert", _C),
                                ("Browse...", "@browse_mask", _B), ("Pattern", "mask_footage"),
                                ("Start", ("mask_start", "mask_end", "mask_step")), ("Image Type", "mask_type", _M))),
        ("Synchronization", (("Camera is", "sync_mode", _M), ("Constraints", "sync_constraints", _M),
                             ("Mirror Points", "mirror_points", _C),
                             ("Adjust Timeshift", "adjust_timeshift", _C), ("Timeshift", "frame_offset"))),
        ("Stereoscopic", (("Camera is", "stereo_mode", _M), ("Rotation Policy", "stereo_policy", _M),
                          ("Orientation", "stereo_side", _M),
                          ("Interocular Distance", "interocular"), ("Vertical Shift", "vertical_shift"),
                          ("Depth Shift", "depth_shift"))),
        ("Rolling Shutter Compensation", (("Rolling Shutter Enabled", "rolling_shutter"),
                                          ("Framewise Time Shift", "rs_readout"), ("Adjust", "rs_adjust", _C),
                                          ("(Visualisation Only) Content Distance", "rs_content_distance"))),
        ("Image Controls", (("Image Controls", "ic_enabled", _M),)),
        # RexJaw's own camera settings, below 3DE's sections
        ("RexJaw", ((None, "rotation_order"), (None, "layer"), (None, "width"), (None, "height"),
                    (None, "input_colorspace"), (None, "filmback"), (None, "pixel_aspect"), (None, "sync_rate"),
                    (None, "stereo_partner_id"), (None, "convergence"))),
    ),
    "group": (
        ("Point Group", (("Point Group Enabled", "enabled", _C), ("Identifier", "name"), ("Point Group Type", "kind"),
                         ("Autom. Determine Rootframes", "auto_rootframes", _C),
                         ("Affect Calculation of Synced Cameras", "affect_synced", _C))),
        ("Postfilter", ()),              # filled by rexjaw/ui/extensions/solve_weights_ui.py
        ("Invert Point Cloud", (("Invert Point Cloud Hint Enabled", "invert_hint", _C),
                                ("Near Point...", "@pick_near", _B), ("Far Point...", "@pick_far", _B))),
        ("Motion Capturing", (("Overall Motion Extraction", "overall_motion", _M), ("Point #1...", "@pick_motion1", _B),
                              ("Point #2...", "@pick_motion2", _B), ("Point #3...", "@pick_motion3", _B))),
        ("RexJaw", ((None, "camera_id"),)),
    ),
    "point": (
        ("Point", (("Identifier", "name"), ("Color", "color"), ("3D Point Color", "color3d", _M),
                   ("Hide From Display Area", "~hidden", _C))),
        ("2D Tracking", (("Trackingmode", "~ts_mode", _M), ("Direction", "~ts_direction", _M),
                         ("RGB Weights", "~ts_rgb"), ("Blurring", "~ts_blur", _M), ("Deep Tracking", "~ts_deep"),
                         ("Compensate Luminance Changes", "~ts_luma", _C), ("Reference Pattern", "~ts_template", _M),
                         ("Rotate Reference Pattern", "~ts_ref_rotate", _C),
                         ("Scale Reference Pattern", "~ts_ref_scale", _C),
                         ("Create Keyframes While Tracking", "~ts_keys_while", _C), ("Sensitivity", "~ts_min_quality"),
                         ("Stop Low Quality Tracking", "~ts_stop_low", _C),
                         ("Spline Tracking Boxes", "~ts_spline_boxes", _C))),
        ("3D Calculation", (("Calculation", "passive"), ("Triangulation Behaviour", "triangulation", _M),
                            ("Survey Type", "survey"), ("Position XYZ", "survey_pos"),
                            ("Approx. Survey Radius", "survey_radius"), ("Infinitely Distant", "infinite", _C),
                            ("Valid", "valid_mode", _M), ("Point Weighting", "~w_mode", _M),
                            ("Static Weight", "~w_weight"),
                            ("Position Weight Blending", "~w_position", _C),
                            ("Timeline Weight Blending", "~w_timeline", _C),
                            ("Mocap Z-Depth Filter", "mocap_zfilter"), "-", ("Approx. Survey Weight", "survey_weight"),
                            ("Survey Source", "survey_source"))),
    ),
    "mesh": (
        ("3D Model", (("Identifier", "name"), ("Model Contains Survey Data", "survey"),
                      ("Is Reference Only", "reference_only", _C),
                      ("Inherit Positions From Regular Points", "inherit_positions", _C),
                      ("Performance Rendering", "performance", _C), ("Keep Full Resolution", "full_res", _C),
                      ("Rendering Quality", "~quality"),
                      ("Proxy Geometry", "proxy", _M), ("Import...", "source"))),
        ("Rendering", (("Show 3D Model", "visible"), ("Red", "~rgb_r"), ("Green", "~rgb_g"),
                       ("Blue", "~rgb_b"), ("Alpha", "alpha"), ("Per Vertex Colors", "vertex_colors", _C),
                       ("Texture Mapping", "texture_mapping", _M), ("UV Map...", "uv_map"),
                       ("Show Points", "show_points", _C), ("Show Lines", "show_lines", _C),
                       ("Show Polygons", "show_polygons", _C), ("Hidden Lines", "hidden_lines", _C),
                       ("Backface Culling", "culling", _M),
                       "-", ("Color", "color"))),
        ("Point Snapping", (("Snap To Point", "snap_to_point", _C), ("Browse...", "@pick_snap_point", _B))),
        ("Statistics", (("Points/Lines/Polygons", "~stats"),)),
    ),
    "lens": (
        ("Lens", (("Identifier", "name"),)),
        ("Focal Length", (("Filmback Width", "~fb_w"), ("Filmback Height", "~fb_h"), ("Focal Length", "focal_mm"),
                          ("Film Aspect", "~film_aspect"), ("Lens Center Offset X/Y", "center_offset"))),
        ("Angle of View", (("Horizontal Angle", "~h_angle"), ("Vertical Angle", "~v_angle"))),
        ("Pixel Aspect", (("Pixel Aspect", "~pixel_aspect"),)),
        ("Custom Parameters", (("Focus Distance", "focus_m"),)),
        ("Lens Distortion", (("Lens Distortion Model", "model"), ("Dynamic Lens Distortion", "dynamic_mode", _M), "-",
                             ("Anamorphic Squeeze", "squeeze"))),
    ),
}
# sections 3DE shows folded until the artist opens them
FOLDED_3DE = {("camera", s) for s in ("8 Bit Color Conversion", "Long-Lat Conversion", "Distortion Grid",
                                      "Camera Constraints", "Autotracking Settings", "Autotracking Masks",
                                      "Synchronization", "Stereoscopic", "Rolling Shutter Compensation")} | {
    ("lens", "Angle of View")}
# 3DE draws these on/off attributes as a toggle button with the label on it
TOGGLE_BUTTONS = {("camera", "enabled"), ("group", "enabled"), ("mesh", "visible")}
# button rows that show what they picked in a read-only field: key -> (attribute, index in a list or None, gate)
PICK_ROWS = {"pick_near": ("invert_near_id", None, "invert_hint"), "pick_far": ("invert_far_id", None, "invert_hint"),
             "pick_motion1": ("motion_point_ids", 0, "overall_motion"),
             "pick_motion2": ("motion_point_ids", 1, "overall_motion"),
             "pick_motion3": ("motion_point_ids", 2, "overall_motion")}
# labels 3DE writes between the fields of a one-line multi-field row
# rows 3DE shows as a slider with the value written on it ("2 Passes", "2.00")
SLIDER_ONLY = {("project", "point_finetune"), ("project", "min_end_finetune"), ("project", "max_end_finetune"),
               ("project", "zoom_end_finetune")}
# the same with the triangle placed by the value between two ends, as 3DE draws its 3D model sliders
SLIDER_BOUNDED = {("mesh", a) for a in ("~quality", "~rgb_r", "~rgb_g", "~rgb_b", "alpha")}
# rows 3DE shows as a value field with a slider beside it
SLIDER_FIELD = {("project", "clip_near_lineup"), ("project", "clip_far_lineup"), ("project", "clip_near_3d"),
                ("project", "clip_far_3d")}


def _footage_is(node, ext: str) -> bool:
    f = str(getattr(node, "footage", "") or "").lower()
    return f.endswith(ext) or getattr(node, "image_type", "") == ext.lstrip(".")


def _synced(project, node) -> bool:
    return any(getattr(c, "sync_mode", "independent") != "independent" for c in project.cameras)


# rows greyed unless the test passes, as in 3DE: (tab, attribute) -> fn(project, node)
GATES = {
    ("camera", "exr_import"): lambda pj, n: _footage_is(n, ".exr"),
    ("camera", "sxr_import"): lambda pj, n: _footage_is(n, ".sxr"),
    ("group", "affect_synced"): _synced,
}

INLINE_LABELS = {"last_frame": "End", "frame_step": "Step", "mask_end": "End", "mask_step": "Step"}

# where RexJaw keeps what 3DE has in another place (the greyed row's tooltip)
ELSEWHERE = {("lens", "Filmback Width"): "camera", ("lens", "Filmback Height"): "camera",
             ("lens", "Pixel Aspect"): "camera"}
TIPS = {("camera", "Pattern"): "In RexJaw the footage path holds the frame number pattern (####)"}
NOT_YET = "Not in RexJaw yet"

# 3DE's named colours (the Color menus of points and models)
COLORS_3DE = (("Red", "#ff3333"), ("Green", "#33ff33"), ("Blue", "#3399ff"), ("Yellow", "#ffcc33"),
              ("Black", "#000000"), ("White", "#ffffff"), ("Gray", "#888888"), ("Purple", "#cc33ff"),
              ("Cyan", "#33ffff"), ("Magenta", "#ff33cc"), ("Orange", "#ff7f00"))


# Preferences > Defaults: Filmback / Focal Length / Focus Distance Units (shown; stored mm / mm / m)
UNIT_ROWS = {"filmback": "filmback", "~fb_w": "filmback", "~fb_h": "filmback", "focal_mm": "focal",
             "focus_m": "focus"}
TO_UNIT = {"filmback": {"mm": 1.0, "cm": 0.1, "in": 1 / 25.4}, "focal": {"mm": 1.0, "cm": 0.1, "in": 1 / 25.4},
           "focus": {"m": 1.0, "cm": 100.0, "mm": 1000.0, "ft": 1 / 0.3048, "in": 1 / 0.0254}}


def display_factor(name: str) -> tuple[float, str]:
    """(stored value * factor = shown value, unit shown) of an attribute row."""
    from rexjaw.ui.start_dirs import UNITS

    cat = UNIT_ROWS.get(name)
    if cat is None:
        return 1.0, ""
    u = UNITS.get(cat, "")
    f = TO_UNIT[cat].get(u)
    return (f, u) if f is not None and f != 1.0 else (1.0, "")


def channel_display_factor(channel: str) -> tuple[float, str]:
    """(stored value * factor = UI display value, display unit) for a Curve Editor channel."""
    from rexjaw.core.curves.channels import RAW
    from rexjaw.ui.start_dirs import UNITS

    ch = channel[len(RAW):] if channel.startswith(RAW) else channel
    if ch == "focus_m":
        f, u = display_factor("focus_m")
        return f, u or UNITS.get("focus", "m")
    return 1.0, ""


# lens rows where 3DE has a Fixed / Adjust / Passive menu instead of an Adjust switch
ADJUST_MENU_ROWS = {("lens", "focal_mm"), ("lens", "~fb_w"), ("lens", "~fb_h"), ("lens", "~film_aspect"),
                    ("lens", "~pixel_aspect")}


class _AdjustMenu(QComboBox):
    """3DE's Fixed / Adjust / Passive menu. Adjust puts the value in the
    Parameter Adjustment window; Fixed and Passive leave it out (RexJaw has no
    separate passive calculation: Passive is kept as Fixed)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        for name in ("Fixed", "Adjust", "Passive"):
            self.addItem(name)
        self.setToolTip("Adjust: include this value in the Parameter Adjustment window")

    def setChecked(self, on: bool) -> None:  # noqa: N802  (same call as the checkboxes)
        if on:
            self.setCurrentIndex(1)
        elif self.currentIndex() == 1:
            self.setCurrentIndex(0)


class _Field:
    """One attribute row: a widget plus how to read and write its value."""

    def __init__(self, widget: QWidget, setter: Callable[[Any], None], signals: list[QWidget]):
        self.widget = widget
        self.setter = setter
        self.signals = signals
        self.boxes: list[Typed] = []       # what is typed into, one box per number of a vector
        self.given: Any = None             # the value shown, with the decimals the boxes leave out

    def show(self, value: Any) -> None:
        for w in self.signals:
            w.blockSignals(True)
        try:
            self.setter(value)
        finally:
            for w in self.signals:
                w.blockSignals(False)
        self.given = value
        for b in self.boxes:
            b.settle()


class AttributeEditor(QWidget):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self.session = session
        # kind -> function(node) returning [(label, value)] for combo-box kinds
        # such as "colorspace" and "layer"; set by the main window.
        self.choice_providers: dict[str, Callable[[Node], list[tuple[str, str]]]] = {}
        self.browse_footage: Callable[[str], None] | None = None   # set by the main window
        # 3DE's button rows ("Near Point...", "Browse..."): key -> fn(node ids); set by extensions
        self.row_actions: dict[str, Callable[[list[str]], None]] = {}
        self._virtual: dict[str, Any] = {}       # "~name" rows of the shown kind (attr_virtual.py)
        self.ids: list[str] = []
        # Extra sections from extensions: fn(nodes) -> (title, widget) or None. The
        # widget may have refresh(); it is called whenever the project changes.
        self.section_hooks: list[Callable[[list[Node]], Any]] = []
        self.extra_widgets: list[QWidget] = []
        self.label_width = LABEL_WIDTH           # narrower in a narrow editor, see _fit_width
        self._open_sections: dict[str, QFormLayout] = {}     # 3DE sections an extension fills
        self.folded: set[tuple[str, str]] = set()   # (node kind, section) folded by the artist
        self._seen_sections: set[tuple[str, str]] = set()
        self.section_heads: dict[str, QPushButton] = {}
        self.fields: dict[str, _Field] = {}
        self._edited: set[tuple[str, str]] = set()
        self._row_labels: dict = {}
        self.adjust_checks: list[tuple[QCheckBox, list[str]]] = []
        self._scale: dict[str, float] = {}       # rows shown in other units (Preferences)
        self._model_shown: tuple | None = None
        # kind -> ids last selected of that kind, for the tabs
        self.remembered: dict[str, list[str]] = {}
        # kind -> id of the node a tab shows when nothing of that kind was
        # selected yet (the main window answers with the current camera, ...)
        self.current_of: Callable[[str], str | None] | None = None
        self.title = QLabel("Nothing selected")
        self.title.setObjectName("nodeTitle")
        self.title.setWordWrap(True)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.body = QWidget()
        self.body.setObjectName("attrBody")          # 3DE's lighter grey ground
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 4, 4, 4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.body)
        # 3DE's Project Notes, under the project's attributes
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Notes on this project, saved with it")
        self.notes.installEventFilter(self)
        self._notes_typed = Typed(self.notes)
        self._rebuilding = False
        notes_box = QWidget()
        nl = QVBoxLayout(notes_box)
        nl.setContentsMargins(4, 2, 4, 4)
        nl.setSpacing(2)
        nl.addWidget(QLabel("Project Notes"))
        nl.addWidget(self.notes, 1)
        self.notes_box = notes_box
        notes_box.hide()
        split = QSplitter(Qt.Vertical)
        split.addWidget(scroll)
        split.addWidget(notes_box)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setChildrenCollapsible(False)
        self.split = split
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.title)          # shown only for a message; 3DE has no title row
        lay.addWidget(split, 1)
        self.tabs = QTabBar()
        self.tabs.setObjectName("attrTabs")
        self.tabs.setShape(QTabBar.RoundedSouth)
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(True)              # 3DE: the tabs share the full width
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setFocusPolicy(Qt.NoFocus)
        for kind, label in TABS:
            self.tabs.setTabData(self.tabs.addTab(label), kind)
        self.tabs.tabBarClicked.connect(self._tab_clicked)
        lay.addWidget(self.tabs)
        self.apply_look()
        session.subscribe(self.refresh)

    def apply_look(self) -> None:
        """3DE Classic keeps the tabs along the bottom; the RexJaw look puts them on top."""
        lay = self.layout()
        top = theme.modern()
        lay.removeWidget(self.tabs)
        lay.insertWidget(0 if top else lay.count(), self.tabs)
        self.tabs.setShape(QTabBar.RoundedNorth if top else QTabBar.RoundedSouth)

    # ----------------------------------------------------------------- binding

    def set_selection(self, node_ids: list[str]) -> None:
        self.finish_typing()
        self.ids = list(node_ids)
        nodes = self._nodes()
        if nodes:
            kind = nodes[0].KIND
            self.remembered[kind] = [n.id for n in nodes]
            from rexjaw.ui.start_dirs import FLAGS

            if FLAGS.get("switch_attr_tab", True):        # Preferences: Switch Attribute Tab Instantly
                self._show_tab(kind)
        self._build()

    def _show_tab(self, kind: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabData(i) == kind:
                self.tabs.blockSignals(True)
                self.tabs.setCurrentIndex(i)
                self.tabs.blockSignals(False)
                return

    def show_kind(self, kind: str) -> None:
        """What a tab shows: the last selected node(s) of that kind, else the
        current one (current camera, its lens, ...), else the first one."""
        self.finish_typing()
        proj = self.session.project
        ids = [i for i in self.remembered.get(kind, []) if proj.try_find(i) is not None]
        if not ids and self.current_of is not None:
            cur = self.current_of(kind)
            ids = [cur] if cur and proj.try_find(cur) is not None else []
        if not ids:
            ids = [n.id for n in proj.iter_nodes() if n.KIND == kind][:1]
        self.ids = ids
        self._show_tab(kind)
        self._build()
        if not ids:
            self._say(f"No {dict(TABS)[kind].lower()} in the project")

    def _say(self, text: str) -> None:
        """The title row: only for a message (nothing selected, several nodes)."""
        self.title.setText(text)
        self.title.setVisible(bool(text) and text != getattr(self, "_name_shown", None))

    def eventFilter(self, obj, ev):  # noqa: N802
        from PySide6.QtCore import QEvent

        if obj is self.notes and ev.type() == QEvent.FocusOut:
            self.commit_notes()
        return super().eventFilter(obj, ev)

    def commit_notes(self) -> None:
        proj, typed = self.session.project, self._notes_typed
        if typed.of != proj.id or not typed.changed():
            return
        typed.settle()
        if proj.notes != typed.now():
            self.session.set_attr(proj.id, "notes", typed.now())

    def finish_typing(self) -> None:
        """Enter what is typed and not entered yet, as a click elsewhere would. Before
        other nodes are shown, a save or an action: buttons and hotkeys take no focus."""
        self.commit_notes()
        box = self.focusWidget()
        for attr, fld in list(self.fields.items()):
            if any(t.box is box for t in fld.boxes):
                if not isinstance(box, QLineEdit):
                    box.interpretText()
                self._box_finished(attr, fld, box, enter=False)
                return

    def _tab_clicked(self, index: int) -> None:
        if index >= 0:
            self.show_kind(self.tabs.tabData(index))

    def _nodes(self) -> list[Node]:
        nodes = [self.session.project.try_find(i) for i in self.ids]
        nodes = [n for n in nodes if n is not None]
        if nodes and len({n.KIND for n in nodes}) > 1:
            first = nodes[0].KIND
            nodes = [n for n in nodes if n.KIND == first]
        return nodes

    def _build(self) -> None:
        self._rebuilding = True            # hiding the box that has the focus "finishes" it
        while self.body_layout.count():
            w = self.body_layout.takeAt(0).widget()
            if w is not None:
                w.hide()           # it is only deleted later
                w.deleteLater()
        self._rebuilding = False
        self.fields.clear()
        self.adjust_checks = []
        self._row_labels = {}
        self._scale.clear()
        self.section_heads = {}
        self._open_sections = {}
        self.extra_widgets = []
        nodes = self._nodes()
        if not nodes:
            self._kind = ""
            self._model_shown = None
            self.notes_box.hide()
            self._name_shown = None
            self._say("Nothing selected")
            return
        n0 = nodes[0]
        self._kind = n0.KIND
        self._model_shown = (n0.KIND, n0.id, getattr(n0, "model", ""), getattr(n0, "dynamic_mode", ""))
        if n0.KIND == "project" and self.notes_box.isHidden():
            self.notes_box.show()
            h = max(200, self.split.height())
            self.split.setSizes([int(h * 0.6), h - int(h * 0.6)])      # 3DE: notes take the lower part
        elif n0.KIND != "project":
            self.notes_box.hide()
        self._name_shown = n0.name if len(nodes) == 1 else None
        self._say(n0.name if len(nodes) == 1 else f"{len(nodes)} {n0.KIND}s selected (edits apply to all)")
        boxes: dict[str, QFormLayout] = {}
        specs = {}
        for spec in n0.ATTRS:
            # With several nodes selected, per-node read-only results (solved
            # position, error) have no single value; showing the first node's
            # (or zeros) misleads (QA m7), so leave them out.
            if spec.hidden or (len(nodes) > 1 and (spec.name == "name" or spec.readonly)):
                continue
            if n0.KIND == "project" and spec.name == "notes":
                continue                                # in the Project Notes pane below
            specs[spec.name] = spec
        placed = self._layout_3de(n0.KIND, specs, boxes)
        for spec in specs.values():
            if spec.name in placed:
                continue
            section, label3de = NAMES_3DE.get(n0.KIND, {}).get(spec.name, (spec.group, ""))
            form = boxes.get(section)
            if form is None:
                # the first section is named after what it shows, as in 3DE ("Point Group")
                title = dict(TABS).get(n0.KIND, section) if section == "General" else section
                form = boxes[section] = self._section(n0.KIND, section, title)
            label = "Identifier" if spec.name == "name" else (label3de or spec.label)
            self._row(form, label, spec)
        for hook in self.section_hooks:
            try:
                got = hook(nodes)
            except Exception:       # an extension must not break the editor
                log.exception("attribute editor section failed")
                got = None
            if got:
                self._add_section(n0.KIND, *got)
        self.body_layout.addStretch(1)
        wheel_scrolls(self.body)
        self._fit_width()
        self.refresh()
        self._fit_height()

    def _fit_width(self) -> None:
        """Everything stays in view in a narrow editor: the label column gives
        way first, and no field insists on showing all of its text."""
        old = self.label_width
        room = self.width()
        self.label_width = int(max(MIN_LABEL_WIDTH, min(LABEL_WIDTH, 0.44 * room, room - VALUE_WIDTH)))
        for w in self.body.findChildren(QWidget):
            if w.minimumWidth() == w.maximumWidth() == old:
                w.setFixedWidth(self.label_width)
            elif isinstance(w, (QLineEdit, QComboBox, QPushButton, QAbstractSpinBox)) and not w.minimumWidth():
                if not (isinstance(w, QLineEdit) and isinstance(w.parent(), (QAbstractSpinBox, QComboBox))):
                    w.setMinimumWidth(MIN_FIELD_WIDTH)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit_width()
        self._fit_height()

    def _section(self, kind: str, section: str, title: str, folded: bool = False) -> QFormLayout:
        """A folding section (3DE's triangle head); returns its form."""
        key = (kind, section)
        if folded and key not in self._seen_sections:
            self.folded.add(key)                 # starts folded the first time it is shown
        self._seen_sections.add(key)
        head = QPushButton()
        head.setObjectName("sectionHead")
        head.setCheckable(True)
        head.setFocusPolicy(Qt.NoFocus)
        box = QWidget()
        box.hide()
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        form.setContentsMargins(4, 2, 4, 4)
        form.setVerticalSpacing(2)

        def fold(on: bool, key=key, head=head, box=box, title=title) -> None:
            head.setText(title)
            head.setIcon(head_icon(on))
            box.setVisible(on)
            (self.folded.discard if on else self.folded.add)(key)
            self._fit_height()

        head.setChecked(key not in self.folded)
        head.toggled.connect(fold)
        self.body_layout.addWidget(head)      # placed before fold() shows it: without a parent
        self.body_layout.addWidget(box)       # it would open as a window of its own
        fold(key not in self.folded)
        self.section_heads[section] = head
        return form

    def _label(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setFixedWidth(self.label_width)   # values line up across sections
        lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lab.setWordWrap(True)
        return lab

    def _adjust_specs(self, kind: str, attr: str, nodes: list[Node]) -> list[tuple[str, list[str]]]:
        """Parameter Adjustment toggles attached to Attribute Editor rows."""
        p = self.session.project
        if kind == "lens":
            if attr in ("focal_mm", "focus_m"):
                return [("Adjust", [f"{n.id}:{attr}" for n in nodes])]
            if attr == "center_offset":
                return [("Adjust X", [f"{n.id}:center_x" for n in nodes]),
                        ("Adjust Y", [f"{n.id}:center_y" for n in nodes])]
            cam_map = {"~fb_w": "filmback_w", "~fb_h": "filmback_h", "~pixel_aspect": "pixel_aspect"}
            if attr in cam_map:
                fld = cam_map[attr]
                keys = [f"{c.id}:{fld}" for n in nodes for c in p.cameras if c.lens_id == n.id]
                return [("Adjust", keys)]
            if attr.startswith("~dist:"):
                name = attr[6:]
                return [("Adjust", [f"{n.id}:dist:{name}" for n in nodes])]
        elif kind == "camera" and attr in ("interocular", "vertical_shift", "depth_shift"):
            return [("Adjust", [f"{n.id}:{attr}" for n in nodes])]
        return []

    def _toggle_adjust(self, keys: list[str], on: bool) -> None:
        from rexjaw.core.adjust import params as P

        if not keys:
            return
        cmds = P.set_adjusted_commands(self.session.project, keys, bool(on))
        if cmds:
            self.session.batch("Toggle Adjust", cmds)

    def _wrap_adjust(self, widget: QWidget, specs_list: list[tuple[str, list[str]]], menu: bool = False) -> QWidget:
        if not specs_list:
            return widget
        holder = QWidget()
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(4)
        if menu:
            m = _AdjustMenu()
            keys = [k for _l, ks in specs_list for k in ks]
            m.setEnabled(bool(keys))
            m.setFocusPolicy(Qt.NoFocus)
            m.activated.connect(lambda i, ks=list(keys): self._toggle_adjust(ks, i == 1))
            hl.addWidget(m)                      # 3DE: the menu left of the value
            hl.addWidget(widget, 1)
            self.adjust_checks.append((m, list(keys)))
            return holder
        hl.addWidget(widget, 1)
        checks = QVBoxLayout()               # two of them one above the other: room for the values
        checks.setSpacing(0)
        hl.addLayout(checks)
        for label, keys in specs_list:
            chk = QCheckBox(label)
            chk.setFocusPolicy(Qt.NoFocus)
            chk.setEnabled(bool(keys))
            chk.setToolTip("Include this parameter in the Parameter Adjustment window")
            chk.toggled.connect(lambda v, ks=list(keys): self._toggle_adjust(ks, v))
            checks.addWidget(chk)
            self.adjust_checks.append((chk, list(keys)))
        return holder

    def _row(self, form: QFormLayout, label: str, spec: AttrSpec, in_value: bool = False) -> None:
        """One attribute row. ``in_value``: the unit goes in the value ("30.0000 mm",
        as 3DE writes it), not in the label."""
        f, u = display_factor(spec.name)
        decimals = max(spec.decimals, 4)
        if self._kind == "camera" and spec.name == "rs_readout":
            nodes = self._nodes()
            fps = max(1e-6, float(getattr(nodes[0], "fps", 24.0))) if nodes else 24.0
            f, u = 1.0 / fps, "s"
            decimals = max(spec.decimals, 6)
            self._rs_fps = float(fps)
        if f != 1.0:
            import dataclasses

            spec = dataclasses.replace(
                spec, unit=u, decimals=decimals,
                minimum=None if spec.minimum is None else spec.minimum * f,
                maximum=None if spec.maximum is None else spec.maximum * f)
            self._scale[spec.name] = f
        fld = self._make_field(spec)
        if f != 1.0:
            raw = fld.setter
            fld.setter = (lambda v, raw=raw, f=f: raw(tuple(float(x) * f for x in v)
                                                      if isinstance(v, (tuple, list)) else float(v) * f))
        spins = [w for w in fld.signals if isinstance(w, (QSpinBox, QDoubleSpinBox))] if in_value and spec.unit else []
        for w in spins:
            w.setSuffix(f" {spec.unit}")
        unit = f" ({spec.unit})" if spec.unit and not spins and (self._kind, spec.name) not in SLIDER_ONLY else ""
        row_widget = self._wrap_adjust(fld.widget, self._adjust_specs(self._kind, spec.name, self._nodes()),
                                       menu=(self._kind, spec.name) in ADJUST_MENU_ROWS)
        lab = self._label(label + unit)
        form.addRow(lab, row_widget)
        self.fields[spec.name] = fld
        self._row_labels[spec.name] = (lab, label + unit)

    def _pending(self, form: QFormLayout, kind: str, label: str, look: str = "") -> None:
        """A 3DE row RexJaw has not got: in place, greyed, saying so."""
        where = ELSEWHERE.get((kind, label))
        tip = TIPS.get((kind, label)) or (f"In RexJaw this is on the {dict(TABS)[where]} tab" if where else NOT_YET)
        if look == "btn" and label.endswith("..."):
            lab = QPushButton(label)
            lab.setFixedWidth(self.label_width)
            w = QLineEdit()
        else:
            lab = self._label(label)
            w = {"chk": QCheckBox, "menu": QComboBox}.get(look, QLineEdit)()
            if look == "btn":
                lab, w = self._label(""), QPushButton(label)
            if isinstance(w, QComboBox):
                w.setMaximumWidth(COMBO_WIDTH)
        for x in (lab, w):
            x.setEnabled(False)
            x.setToolTip(tip)
            x.setProperty("pending", True)
        form.addRow(lab, w)

    def _action_row(self, form: QFormLayout, label: str, key: str) -> None:
        """A 3DE button row: runs row_actions[key] on the shown nodes. Pick rows
        (Near Point..., Point #1...) show the picked point's name, or <undefined>,
        in a read-only field, and are greyed until their switch is on."""
        b = QPushButton(label)
        b.setFocusPolicy(Qt.NoFocus)
        fn = self.row_actions.get(key)
        ok = fn is not None and bool(self.ids)
        if fn is not None:
            b.clicked.connect(lambda _c=False, fn=fn: (fn(list(self.ids)), self.refresh()))
        pick = PICK_ROWS.get(key)
        nodes = self._nodes()
        if pick is None or not nodes:
            b.setEnabled(ok)
            form.addRow(self._label(""), b)
            return
        attr, idx, gate = pick
        node = nodes[0]
        g = getattr(node, gate, None)
        ok = ok and bool(g) and g != "off"
        raw = str(getattr(node, attr, "") or "")
        pid = (raw.split()[idx] if idx is not None and len(raw.split()) > idx else "") if idx is not None else raw
        pt = self.session.project.try_find(pid) if pid else None
        field = QLineEdit(f'"{pt.name}"' if pt is not None else "<undefined>")
        field.setReadOnly(True)
        b.setFixedWidth(self.label_width)
        for w in (b, field):
            w.setEnabled(ok)
        form.addRow(b, field)

    def _lens_row(self, form: QFormLayout, label: str) -> None:
        """3DE's camera Lens row: a "Lens..." button (a menu of the project's
        lenses) left of a read-only field with the lens name."""
        b = QPushButton(label)
        b.setFocusPolicy(Qt.NoFocus)
        b.setFixedWidth(self.label_width)
        field = QLineEdit()
        field.setReadOnly(True)
        menu = QMenu(b)

        def fill() -> None:
            menu.clear()
            for lens in self.session.project.lenses:
                act = menu.addAction(lens.name)
                act.triggered.connect(lambda _c=False, i=lens.id: self._commit("lens_id", i))
            if menu.isEmpty():
                menu.addAction("(no lens)").setEnabled(False)

        menu.aboutToShow.connect(fill)
        b.setMenu(menu)

        def show(lens_id) -> None:
            lens = self.session.project.try_find(lens_id) if lens_id else None
            field.setText(f'"{lens.name}"' if lens is not None else "<undefined>")

        form.addRow(b, field)
        self.fields["lens_id"] = _Field(field, show, [field])

    def _toggle_row(self, form: QFormLayout, label: str, spec: AttrSpec) -> None:
        """3DE's on/off button with its label on it ("Camera Enabled")."""
        b = QPushButton(label)
        b.setCheckable(True)
        b.setFocusPolicy(Qt.NoFocus)
        b.setObjectName("toggleRow")
        b.setMinimumWidth(60)
        b.setMaximumWidth(LABEL_WIDTH)
        b.setEnabled(not spec.readonly)
        b.toggled.connect(lambda v, n=spec.name: self._commit(n, bool(v)))
        form.addRow(self._label(""), b)
        self.fields[spec.name] = _Field(b, b.setChecked, [b])

    def _layout_3de(self, kind: str, specs: dict, boxes: dict) -> set[str]:
        """3DE's sections and rows (LAYOUT_3DE); returns the attributes placed."""
        placed: set[str] = set()
        self._virtual = {}
        for section, rows in LAYOUT_3DE.get(kind, ()):
            from rexjaw.ui.attr_virtual import VIRTUAL

            known = set(specs) | set(VIRTUAL.get(kind, {}))
            has = any(isinstance(r, tuple) and isinstance(r[1], (str, tuple)) and
                      all(a in known for a in ((r[1],) if isinstance(r[1], str) else r[1]))
                      for r in rows)
            form = boxes[section] = self._section(kind, section, section,
                                                  folded=bool(rows) and not has or (kind, section) in FOLDED_3DE)
            if not rows:                 # its place in 3DE's order; an extension fills it
                self._open_sections[section] = form
            extra = False
            for r in rows:
                if r == "-":
                    extra = True
                    line = QWidget()
                    line.setObjectName("sectionRule")
                    line.setFixedHeight(1)
                    line.setStyleSheet(f"background: {theme.MUTED};")
                    form.addRow(line)
                    continue
                label, attr, *look = r
                if attr == "footage" and "footage" in specs:
                    b = QPushButton(label)           # 3DE: Browse... left of the footage path
                    b.setFixedWidth(self.label_width)
                    b.setFocusPolicy(Qt.NoFocus)
                    ok = self.browse_footage is not None and len(self.ids) == 1
                    b.setEnabled(ok)
                    if ok:
                        b.clicked.connect(lambda _c=False: self.browse_footage(self.ids[0]))
                    self._browse_in_label = True
                    fld = self._make_field(specs["footage"])
                    self._browse_in_label = False
                    form.addRow(b, fld.widget)
                    self.fields["footage"] = fld
                    placed.add("footage")
                    continue
                if isinstance(attr, str) and attr.startswith("@"):
                    self._action_row(form, label, attr[1:])
                    continue
                if isinstance(attr, str) and attr.startswith("~"):
                    from rexjaw.ui.attr_virtual import VIRTUAL

                    v = VIRTUAL.get(kind, {}).get(attr)
                    if v is None:
                        self._pending(form, kind, label, look[0] if look else "")
                        continue
                    if v.spec.readonly and len(self.ids) > 1:
                        continue
                    self._virtual[attr] = v
                    specs = {**specs, attr: v.spec}
                if isinstance(attr, tuple):
                    from rexjaw.ui.attr_virtual import VIRTUAL

                    for a in attr:
                        v = VIRTUAL.get(kind, {}).get(a) if a.startswith("~") else None
                        if v is not None and not (v.spec.readonly and len(self.ids) > 1):
                            self._virtual[a] = v
                            specs = {**specs, a: v.spec}
                if kind == "camera" and attr == "lens_id" and "lens_id" in specs:
                    self._lens_row(form, label)
                    placed.add("lens_id")
                    continue
                attrs = (attr,) if isinstance(attr, str) else tuple(attr or ())
                got = [specs[a] for a in attrs if a in specs]
                if not attrs or (not got and not extra):
                    self._pending(form, kind, label, look[0] if look else "")
                    continue
                if not got:
                    continue
                if len(got) == 1 and (kind, got[0].name) in TOGGLE_BUTTONS:
                    self._toggle_row(form, label, got[0])
                elif len(got) == 1:
                    sp = got[0]
                    self._row(form, label or sp.label, sp, in_value=bool(label))
                else:
                    holder = QWidget()
                    hl = QHBoxLayout(holder)
                    hl.setContentsMargins(0, 0, 0, 0)
                    for sp in got:
                        fld = self._make_field(sp)
                        if sp.name in INLINE_LABELS:
                            hl.addWidget(QLabel(INLINE_LABELS[sp.name]))
                        hl.addWidget(fld.widget)
                        self.fields[sp.name] = fld
                    form.addRow(self._label(label), holder)
                placed.update(sp.name for sp in got)
                # a virtual row ("~calc_range") stands for the raw attribute of the
                # same name: list that one no second time among RexJaw's own rows
                placed.update(sp.name[1:] for sp in got if sp.name.startswith("~"))
            if kind == "lens" and section == "Lens Distortion" and len(self._nodes()) == 1:
                self._add_lens_distortion_rows(form, self._nodes()[0])
        return placed

    def _add_lens_distortion_rows(self, form: QFormLayout, lens: Node) -> None:
        """Append active lens model parameters (slider + Adjust toggle) into Lens Distortion section."""
        from rexjaw.core.commands import SetData
        from rexjaw.core.lens import focal_at, focus_at, get_model, lens_params
        from rexjaw.core.lens.editing import create_dynamic_stop_commands, param_mode, set_param_commands
        from rexjaw.ui.attr_virtual import Virtual

        model = get_model(getattr(lens, "model", "none"))

        def _cam_and_frame(proj, lnode):
            cam = next((c for c in proj.cameras if c.lens_id == lnode.id), None)
            win = self.window()
            pb = getattr(win, "playback", None)
            frame = int(pb.frame) if pb is not None else int(getattr(cam, "first_frame", 1) if cam else 1)
            return cam, frame

        for dp in model.params:
            vname = f"~dist:{dp.name}"
            d_default = float(dp.default)

            def _get(proj, node, n=dp.name, df=d_default):
                cam, frame = _cam_and_frame(proj, node)
                if param_mode(node, n) == "dynamic":
                    return float(lens_params(node, frame, cam).get(n, df))
                return float(node.distortion.get(n, df))

            def _set(proj, nodes, val, n=dp.name):
                cmds = []
                for node in nodes:
                    cam, frame = _cam_and_frame(proj, node)
                    if param_mode(node, n) != "static":
                        cmds.extend(set_param_commands(node, n, float(val), frame, cam))
                    else:
                        cmds.append(SetData(node.id, "distortion", dict(node.distortion) | {n: float(val)}, f"Set {n}"))
                return cmds

            v = Virtual(
                AttrSpec(vname, dp.label, "float", unit=dp.unit, decimals=max(4, dp.decimals),
                         minimum=dp.minimum, maximum=dp.maximum),
                _get,
                _set,
            )
            self._virtual[vname] = v
            self._row(form, dp.label, v.spec)
        if getattr(lens, "dynamic_mode", "off") != "off" and model.params:
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(4)
            b_stop = QPushButton("Create Dynamic Stop")
            b_stop.setFocusPolicy(Qt.NoFocus)
            b_stop.setToolTip("Add/initialize dynamic distortion lookup stop at current frame focal/focus")
            b_stop.clicked.connect(lambda _c=False: self._create_dyn_stop(model.params[0].name))
            b_edit = QPushButton("Edit Dynamic Table...")
            b_edit.setFocusPolicy(Qt.NoFocus)
            b_edit.setToolTip("Edit dynamic distortion focal/focus table")
            b_edit.clicked.connect(lambda _c=False: self._edit_dyn_table(model.params[0].name))
            hl.addWidget(b_stop)
            hl.addWidget(b_edit)
            form.addRow(self._label("Dynamic Keys"), holder)

    def _create_dyn_stop(self, default_param: str) -> None:
        from rexjaw.core.lens.editing import create_dynamic_stop_commands

        nodes = self._nodes()
        if not nodes or nodes[0].KIND != "lens":
            return
        lens = nodes[0]
        proj = self.session.project
        cam = next((c for c in proj.cameras if c.lens_id == lens.id), None)
        win = self.window()
        pb = getattr(win, "playback", None)
        frame = int(pb.frame) if pb is not None else int(getattr(cam, "first_frame", 1) if cam else 1)
        names = list(lens.dynamic) or [default_param]
        cmds = create_dynamic_stop_commands(lens, names, frame, cam)
        if cmds:
            self.session.batch("Create dynamic distortion stop", cmds)
        self.refresh()

    def _edit_dyn_table(self, default_param: str) -> None:
        from PySide6.QtWidgets import QDialog
        from rexjaw.core.commands import SetData
        from rexjaw.core.lens import focal_at, focus_at, lens_params
        from rexjaw.core.lens.dynamic import validate_table
        from rexjaw.core.lens.editing import create_dynamic_stop_commands
        from rexjaw.ui.extensions.lens_editor import DynamicTableDialog

        nodes = self._nodes()
        if not nodes or nodes[0].KIND != "lens":
            return
        lens = nodes[0]
        proj = self.session.project
        cam = next((c for c in proj.cameras if c.lens_id == lens.id), None)
        win = self.window()
        pb = getattr(win, "playback", None)
        frame = int(pb.frame) if pb is not None else int(getattr(cam, "first_frame", 1) if cam else 1)
        if not lens.dynamic:
            cmds = create_dynamic_stop_commands(lens, [default_param], frame, cam)
            if cmds:
                self.session.batch("Initialize dynamic table", cmds)
            lens = self.session.project.try_find(lens.id)
        if lens is None or not lens.dynamic:
            return
        name = default_param if default_param in lens.dynamic else next(iter(lens.dynamic))
        cur = float(lens_params(lens, frame, cam).get(name, 0.0))
        dlg = DynamicTableDialog(lens.dynamic[name], name, focal_at(cam, lens, frame),
                                 focus_at(cam, lens, frame), cur, self)
        if dlg.exec() == QDialog.Accepted:
            table = dlg.result_table()
            validate_table(table)
            dyn = dict(lens.dynamic) | {name: table}
            self.session.batch(f"Dynamic table {name}", [SetData(lens.id, "dynamic", dyn)])
            self.refresh()

    def _fit_height(self) -> None:
        """Never squeeze rows below their natural height (the scroll area
        scrolls instead); the width still follows the dock. Sizes settle only
        after the new widgets are polished, hence the deferred call."""
        def fit() -> None:
            try:
                self.body.setMinimumHeight(0)
                self.body_layout.activate()
                self.body.setMinimumHeight(self.body_layout.sizeHint().height())
            except RuntimeError:      # editor already deleted
                pass

        fit()
        QTimer.singleShot(0, fit)

    def _add_section(self, kind: str, title: str, widget: QWidget) -> None:
        form = self._open_sections.pop(title, None)
        if form is not None:
            form.addRow(widget)
            self.extra_widgets.append(widget)
            return
        key = (kind, title)
        head = QPushButton()
        head.setObjectName("sectionHead")
        head.setCheckable(True)
        head.setFocusPolicy(Qt.NoFocus)
        widget.hide()

        def fold(on: bool) -> None:
            head.setText(title)
            head.setIcon(head_icon(on))
            widget.setVisible(on)
            (self.folded.discard if on else self.folded.add)(key)
            self._fit_height()

        head.setChecked(key not in self.folded)
        head.toggled.connect(fold)
        self.body_layout.addWidget(head)
        self.body_layout.addWidget(widget)
        fold(key not in self.folded)
        self.extra_widgets.append(widget)

    def refresh(self) -> None:
        nodes = self._nodes()
        if not nodes:
            if self.fields:
                self._build()
            return
        n0 = nodes[0]
        if getattr(self, "_model_shown", None) != (n0.KIND, n0.id, getattr(n0, "model", ""),
                                                 getattr(n0, "dynamic_mode", "")):
            self._build()
            return
        if n0.KIND == "camera" and "rs_readout" in self.fields:
            cur_fps = max(1e-6, float(getattr(n0, "fps", 24.0)))
            if abs(cur_fps - float(getattr(self, "_rs_fps", 0.0))) > 1e-6:
                self._build()
                return
        if len(nodes) == 1:
            self._name_shown = n0.name
            self._say(n0.name)
        if n0.KIND == "project":
            self._notes_typed.show_text(n0.notes, n0.id)
        for name, fld in self.fields.items():
            v = self._virtual.get(name)
            if v is not None:
                try:
                    fld.show(v.get(self.session.project, n0))
                except Exception:          # a virtual row must never break the editor
                    log.exception("attribute row %s", name)
                continue
            fld.show(getattr(n0, name))
        self._show_edited()
        for (kind, attr), test in GATES.items():
            fld = self.fields.get(attr)
            if fld is None or kind != n0.KIND:
                continue
            try:
                ok = bool(test(self.session.project, n0))
            except Exception:
                ok = True
            for w in fld.signals:
                w.setEnabled(ok)
        from rexjaw.core.adjust import params as P
        adjusted = P.adjusted_keys(self.session.project)
        for chk, keys in self.adjust_checks:
            chk.blockSignals(True)
            chk.setChecked(bool(keys) and all(k in adjusted for k in keys))
            chk.blockSignals(False)
        for w in self.extra_widgets:
            fn = getattr(w, "refresh", None)
            if fn is not None:
                fn()

    # ------------------------------------------------------------------ commit

    def mark_edited(self, attr: str) -> None:
        """3DE: a row edited since the last calc shows " (*)" after its label."""
        for n in self._nodes():
            self._edited.add((n.id, attr))
        self._show_edited()

    def clear_edited(self) -> None:
        """A calc ran: the " (*)" marks go."""
        self._edited.clear()
        self._show_edited()

    def _show_edited(self) -> None:
        ids = {n.id for n in self._nodes()}
        for attr, (lab, text) in getattr(self, "_row_labels", {}).items():
            try:
                lab.setText(text + (" (*)" if any((i, attr) in self._edited for i in ids) else ""))
            except RuntimeError:            # label already deleted
                pass

    def _stored(self, attr: str, value: Any) -> Any:
        """A value as shown (in the preferences' units), in the units of the project."""
        f = self._scale.get(attr, 1.0)
        if f == 1.0:
            return value
        return tuple(float(x) / f for x in value) if isinstance(value, (tuple, list)) else float(value) / f

    def _commit(self, attr: str, value: Any) -> None:
        self._set(attr, self._stored(attr, value))

    def _typed_in(self, spec: AttrSpec, fld: _Field, boxes: list[QWidget]) -> _Field:
        """``boxes`` are what the artist types into for ``fld``."""
        fld.boxes = [Typed(b) for b in boxes]
        for b in boxes:
            # with the focus still there it was Enter, or a menu that opens
            b.editingFinished.connect(lambda b=b: self._box_finished(
                spec.name, fld, b, enter=b.hasFocus() and QApplication.activePopupWidget() is None))
        return fld

    def _box_finished(self, attr: str, fld: _Field, box: QWidget, enter: bool) -> None:
        """Enter was pressed in a box, or it only lost the focus. What was typed goes to
        the nodes shown; of a vector, that number alone. With nothing typed, Enter
        gives the value shown (the first node's) to all nodes selected."""
        if self._rebuilding:
            return
        i = next(k for k, t in enumerate(fld.boxes) if t.box is box)
        part = i if len(fld.boxes) > 1 else None
        if fld.boxes[i].changed():
            value = self._stored(attr, fld.boxes[i].now())
        elif enter and len(self._nodes()) > 1:
            value = fld.given if part is None else fld.given[i]
        else:
            return
        fld.boxes[i].settle()
        self._set(attr, value, part)

    def _set(self, attr: str, value: Any, part: int | None = None) -> None:
        """Set an attribute of the nodes shown; with ``part`` only that number of a
        vector, the others stay as each node has them."""
        def new(now: Any) -> Any:
            return value if part is None else tuple(value if i == part else x for i, x in enumerate(now))

        proj, nodes = self.session.project, self._nodes()
        v = self._virtual.get(attr)
        if v is not None:
            self.mark_edited(attr)
            try:
                cmds = v.cmds(proj, nodes, value) if part is None else \
                    [c for n in nodes for c in v.cmds(proj, [n], new(v.get(proj, n)))]
                if cmds:
                    self.session.batch(f"Set {v.spec.label}", cmds)
            except (ValueError, KeyError) as exc:
                log.warning("%s", exc)
            self.refresh()
            return
        edits = [(n.id, attr, new(getattr(n, attr))) for n in nodes]
        edits = [(i, a, x) for (i, a, x), n in zip(edits, nodes) if getattr(n, attr) != x]
        if not edits:
            return
        self.mark_edited(attr)
        try:
            self.session.set_attrs(edits, label=f"Set {attr}")
        except (ValueError, KeyError) as exc:
            log.warning("%s", exc)
            self.refresh()

    # ----------------------------------------------------------------- widgets

    def _make_field(self, spec: AttrSpec) -> _Field:
        k = spec.kind
        key = (getattr(self, "_kind", ""), spec.name)
        if k in ("float", "int") and key in SLIDER_ONLY | SLIDER_BOUNDED and not spec.readonly:
            return self._slider_only(spec)
        if k == "float":
            w = self._spin(spec)
            if (key in SLIDER_FIELD or getattr(self, "_kind", "") == "lens") and not spec.readonly:
                return self._typed_in(spec, self._slider_field(spec, w), [w])
            return self._typed_in(spec, _Field(w, w.setValue, [w]), [w])
        if k == "int":
            w = QSpinBox()
            w.setButtonSymbols(QSpinBox.NoButtons)     # 3DE's fields have no arrows
            w.setRange(int(spec.minimum if spec.minimum is not None else -2**31 + 1),
                       int(spec.maximum if spec.maximum is not None else 2**31 - 1))
            w.setKeyboardTracking(False)
            w.setReadOnly(spec.readonly)
            return self._typed_in(spec, _Field(w, w.setValue, [w]), [w])
        menu = BOOL_MENUS.get((getattr(self, "_kind", ""), spec.name))
        if k == "bool" and menu:
            w = QComboBox()
            w.addItem(menu[0], False)
            w.addItem(menu[1], True)
            w.setMaximumWidth(COMBO_WIDTH)
            w.setEnabled(not spec.readonly)
            w.activated.connect(lambda _i: self._commit(spec.name, bool(w.currentData())))
            return _Field(w, lambda v: w.setCurrentIndex(1 if v else 0), [w])
        if k == "bool":
            w = QCheckBox()
            w.setEnabled(not spec.readonly)
            w.toggled.connect(lambda v: self._commit(spec.name, bool(v)))
            return _Field(w, w.setChecked, [w])
        if k == "enum":
            w = QComboBox()
            names = CHOICES_3DE.get(f"{getattr(self, '_kind', '')}.{spec.name}") or CHOICES_3DE.get(spec.name, {})
            for c in spec.choices:
                w.addItem(names.get(c, c), c)
            w.setMaximumWidth(COMBO_WIDTH)          # 3DE's menus are short
            w.setMinimumWidth(60)                   # a narrow editor cuts the menu, not the rows beside it
            w.setEnabled(not spec.readonly)
            w.activated.connect(lambda _i: self._commit(spec.name, w.currentData()))
            return _Field(w, lambda v: w.setCurrentIndex(max(0, w.findData(v))), [w])
        if k == "ref":
            return self._ref_field(spec)
        if k in self.choice_providers:
            return self._choice_field(spec, self.choice_providers[k])
        if k in ("vec2", "vec3"):
            return self._vec_field(spec, 2 if k == "vec2" else 3)
        if k == "color" and theme.tool_ui():
            return self._color_menu(spec)
        if k == "color":
            w = QPushButton()
            w.setFixedWidth(80)

            def show(c: str) -> None:
                w.setText(c)
                w.setStyleSheet(f"background: {c}; color: #111;")

            def pick() -> None:
                c = QColorDialog.getColor(QColor(w.text()), self, "Point colour")
                if c.isValid():
                    self._commit(spec.name, c.name())

            w.clicked.connect(pick)
            return _Field(w, show, [w])
        # str
        w = QLineEdit()
        w.setReadOnly(spec.readonly)
        if (spec.name == "footage" and self.browse_footage is not None and len(self.ids) == 1
                and not getattr(self, "_browse_in_label", False)):
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(2)
            b = QPushButton("Browse...")
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _c=False: self.browse_footage(self.ids[0]))
            row.addWidget(w, 1)
            row.addWidget(b)
            return self._typed_in(spec, _Field(holder, lambda v: w.setText(str(v)), [w]), [w])
        return self._typed_in(spec, _Field(w, lambda v: w.setText(str(v)), [w]), [w])

    def _color_menu(self, spec: AttrSpec) -> _Field:
        """3DE's Color menu: named colours with a swatch, and Custom... for any other."""
        w = QComboBox()
        w.setMaximumWidth(160)

        def swatch(c: str) -> QIcon:
            pm = QPixmap(12, 12)
            pm.fill(QColor(c))
            return QIcon(pm)

        def show(c: str) -> None:
            w.clear()
            for name, hexc in COLORS_3DE:
                w.addItem(swatch(hexc), name, hexc)
            i = w.findData(str(c).lower())
            if i < 0:
                w.addItem(swatch(c), str(c), str(c))
                i = w.count() - 1
            w.addItem("Custom...", "")
            w.setCurrentIndex(i)

        def picked(_i: int) -> None:
            c = w.currentData()
            if not c:
                got = QColorDialog.getColor(QColor(w.itemData(0)), self, "Color")
                if not got.isValid():
                    self.refresh()
                    return
                c = got.name()
            self._commit(spec.name, c)

        w.activated.connect(picked)
        return _Field(w, show, [w])

    def _slider_only(self, spec: AttrSpec) -> _Field:
        """3DE's slider row: the value (and unit word) written on the slider."""
        from rexjaw.ui.delta_slider import DeltaSlider

        dec = 0 if spec.kind == "int" else min(spec.decimals, 4)
        suffix = f" {spec.unit}" if spec.unit else ""
        bounded = (getattr(self, "_kind", ""), spec.name) in SLIDER_BOUNDED
        if bounded:
            dec = 2
        sl = DeltaSlider(spec.minimum, spec.maximum if bounded else None, dec, suffix=suffix,
                         step=1.0 if dec == 0 else 10.0 ** -dec)
        sl.setToolTip(f"{spec.label}: " + ("click or drag" if bounded else "drag left / right (Shift fine, Ctrl coarse)")
                      + ", double-click to type")
        sl.setAccessibleName(spec.label)
        conv = int if spec.kind == "int" else float
        if bounded:                                  # the views follow the drag; one undo step at the end
            sl.moved.connect(lambda v: self._preview(spec.name, v))
            sl.released.connect(self._end_preview)

        def commit(v: float) -> None:
            self._end_preview()
            self._commit(spec.name, conv(v))

        sl.committed.connect(commit)
        return _Field(sl, lambda v: sl.setValue(float(v)), [sl])

    _previewed = None         # [(model, its values before the slider drag)] while one is on
    live_view = None          # set by the main window: repaint the views, the panels stay as they are

    def _preview(self, attr: str, value: float) -> None:
        """Show a model slider's value in the views while it is dragged, off the undo stack."""
        nodes = [n for n in self._nodes() if n.KIND == "mesh"]
        if self._previewed is None:
            self._previewed = [(n, {k: getattr(n, k) for k in ("color", "alpha", "quality")}) for n in nodes]
        v = self._virtual.get(attr)
        if v is None:
            for n in nodes:
                setattr(n, attr, n.spec(attr).coerce(value))
        else:
            for c in v.cmds(self.session.project, nodes, value):
                node = self.session.project.find(c.node_id)
                setattr(node, c.attr, node.spec(c.attr).coerce(c.value))
        if self.live_view is not None:
            self.live_view()

    def _end_preview(self) -> None:
        """Put the models back as they were before the drag (the commit follows)."""
        old, self._previewed = self._previewed, None
        for n, values in old or ():
            for k, v in values.items():
                setattr(n, k, v)
        if old and self.live_view is not None:
            self.live_view()

    def _slider_field(self, spec: AttrSpec, spin: QDoubleSpinBox) -> _Field:
        """A lens value as 3DE shows it: the field, and a slider beside it to drag
        the value (one undo step on release)."""
        from rexjaw.ui.delta_slider import DeltaSlider

        sl = DeltaSlider(spec.minimum, None, min(spec.decimals, 4), step=0.01)
        sl.minimum = spec.minimum                    # open slider, kept above the minimum
        sl.setToolTip(f"{spec.label}: drag left / right (Shift fine, Ctrl coarse), double-click to type")
        sl.setAccessibleName(spec.label)
        sl.moved.connect(spin.setValue)
        sl.released.connect(self.refresh)            # back where it began: the box shows all decimals again
        sl.committed.connect(lambda v: self._commit(spec.name, v))
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(spin, 2)
        row.addWidget(sl, 3)

        def show(v) -> None:
            spin.setValue(v)
            sl.setValue(v)

        return _Field(holder, show, [spin])

    def _spin(self, spec: AttrSpec) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setMinimumWidth(60)
        w.setButtonSymbols(QDoubleSpinBox.NoButtons)
        w.setDecimals(spec.decimals)
        w.setRange(spec.minimum if spec.minimum is not None else -_BIG,
                   spec.maximum if spec.maximum is not None else _BIG)
        w.setKeyboardTracking(False)
        w.setReadOnly(spec.readonly)
        return w

    def _vec_field(self, spec: AttrSpec, n: int) -> _Field:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        spins = [self._spin(spec) for _ in range(n)]
        for s in spins:
            row.addWidget(s)

        def show(v) -> None:
            for s, x in zip(spins, v):
                s.setValue(float(x))

        return self._typed_in(spec, _Field(holder, show, list(spins)), spins)

    def _choice_field(self, spec: AttrSpec, provider: Callable[[Node], list[tuple[str, str]]]) -> _Field:
        w = QComboBox()

        def show(value: str) -> None:
            nodes = self._nodes()
            w.clear()
            choices = provider(nodes[0]) if nodes else []
            for label, val in choices:
                w.addItem(label, val)
            i = w.findData(value)
            if i < 0 and value:
                w.addItem(f"{value} (not available)", value)
                i = w.count() - 1
            w.setCurrentIndex(max(0, i))

        w.activated.connect(lambda _i: self._commit(spec.name, w.currentData() or ""))
        return _Field(w, show, [w])

    def _ref_field(self, spec: AttrSpec) -> _Field:
        w = QComboBox()

        def fill() -> None:
            w.clear()
            w.addItem("(none)", "")
            own = set(self.ids)
            for node in self.session.project.iter_nodes():
                if node.KIND == spec.ref_kind and node.id not in own:
                    w.addItem(node.name, node.id)

        def show(node_id: str) -> None:
            fill()
            i = w.findData(node_id)
            w.setCurrentIndex(i if i >= 0 else 0)

        w.activated.connect(lambda _i: self._commit(spec.name, w.currentData() or ""))
        return _Field(w, show, [w])
