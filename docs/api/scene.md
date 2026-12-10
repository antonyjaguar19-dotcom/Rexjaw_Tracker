# Scene model (`rexjaw.core.scene`)

Scene model: project, cameras, lenses, point groups, points.

Every editable value on a node is described by an AttrSpec, so the attribute
editor and the SetAttr command can work on any node without special cases.
Pure Python and NumPy; no Qt.

Coordinates, units and channel names: see docs/CONVENTIONS.md.

## Lens (`lens`)

Lens(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, model: 'str' = 'none', focal_mm: 'float' = 35.0, focus_m: 'float' = 10.0, center_offset: 'tuple[float, float]' = (0.0, 0.0), squeeze: 'float' = 1.0, distortion: 'dict[str, float]' = <factory>, dynamic: 'dict[str, Any]' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `model` | Distortion model | enum |  | Lens | one of none, classic, radial_standard_deg4, radial_fisheye_deg8, anamorphic_standard_deg4, anamorphic_deg6, anamorphic_rescaled_deg4 |
| `focal_mm` | Focal length | float | mm | Lens | range 0.1 .. 5000 |
| `focus_m` | Focus distance | float | m | Lens | range 0.01 .. 1000000.0 |
| `center_offset` | Lens centre offset | vec2 | mm | Lens |  |
| `squeeze` | Anamorphic squeeze | float |  | Lens | range 0.1 .. 4.0 |

Other fields (edited through `Session.set_data` / `set_track`): `distortion`, `dynamic`

## Camera (`camera`)

Camera(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, kind: 'str' = 'sequence', lens_id: 'str' = '', rotation_order: 'str' = 'ZXY', stereo_partner_id: 'str' = '', footage: 'str' = '', input_colorspace: 'str' = '', width: 'int' = 0, height: 'int' = 0, layer: 'str' = '', first_frame: 'int' = 1, last_frame: 'int' = 100, fps: 'float' = 24.0, frame_offset: 'int' = 0, sync_rate: 'float' = 1.0, interocular: 'float' = 6.5, convergence: 'float' = 0.0, filmback: 'tuple[float, float]' = (36.0, 24.0), pixel_aspect: 'float' = 1.0, rolling_shutter: 'bool' = False, rs_readout: 'float' = 0.0, ic_exposure: 'float' = 0.0, ic_gamma: 'float' = 1.0, ic_contrast: 'float' = 1.0, ic_saturation: 'float' = 1.0, ic_sharpen: 'float' = 0.0, ic_channel: 'str' = 'rgb', ic_invert: 'bool' = False, ic_red: 'float' = 0.0, ic_green: 'float' = 0.0, ic_blue: 'float' = 0.0, ic_brightness: 'float' = 0.0, ic_curve: 'str' = '', ic_color_on: 'bool' = True, ic_curves_on: 'bool' = False, ic_blur_on: 'bool' = True, rootframe_a: 'int' = -2147483648, rootframe_b: 'int' = -2147483648, postfilter: 'dict' = <factory>, locked_frames: 'dict' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `kind` | Camera type | enum |  | Camera | one of sequence, reference |
| `lens_id` | Lens | ref |  | Camera | id of a lens |
| `rotation_order` | Rotation order | enum |  | Camera | one of XYZ, XZY, YXZ, YZX, ZXY, ZYX |
| `stereo_partner_id` | Stereo partner | ref |  | Camera | id of a camera |
| `interocular` | Interocular | float |  | Stereo | range -1000000.0 .. 1000000.0 |
| `convergence` | Convergence | float | deg | Stereo | range -90 .. 90 |
| `footage` | Live action footage | str |  | Footage |  |
| `input_colorspace` | Colour space | colorspace |  | Footage |  |
| `width` | Plate width | int | px | Footage | range 0 .. 100000 |
| `height` | Plate height | int | px | Footage | range 0 .. 100000 |
| `layer` | EXR layer | layer |  | Footage |  |
| `first_frame` | First frame | int |  | Footage | range -10000000.0 .. 10000000.0 |
| `last_frame` | Last frame | int |  | Footage | range -10000000.0 .. 10000000.0 |
| `fps` | Frame rate | float | fps | Footage | range 0.1 .. 1000 |
| `frame_offset` | Sync offset | int | frames | Footage | range -1000000.0 .. 1000000.0 |
| `sync_rate` | Sync rate | float | shot frames/frame | Footage | range 0.001 .. 1000.0 |
| `filmback` | Filmback | vec2 | mm | Sensor |  |
| `pixel_aspect` | Pixel aspect | float |  | Sensor | range 0.1 .. 4.0 |
| `rolling_shutter` | Rolling shutter | bool |  | Sensor |  |
| `rs_readout` | Readout time | float | frame | Sensor | range 0.0 .. 1.0 |
| `ic_exposure` | Exposure | float | stops | Image controls | range -20 .. 20 |
| `ic_gamma` | Gamma | float |  | Image controls | range 0.05 .. 10 |
| `ic_contrast` | Contrast | float |  | Image controls | range 0.0 .. 10 |
| `ic_saturation` | Saturation | float |  | Image controls | range 0.0 .. 10 |
| `ic_red` | Red | float |  | Image controls | range -1.0 .. 1.0 |
| `ic_green` | Green | float |  | Image controls | range -1.0 .. 1.0 |
| `ic_blue` | Blue | float |  | Image controls | range -1.0 .. 1.0 |
| `ic_brightness` | Brightness | float |  | Image controls | range -1.0 .. 1.0 |
| `ic_sharpen` | Sharpen | float |  | Image controls | range -1.0 .. 5 |
| `ic_curve` | Curve | str |  | Image controls |  |
| `ic_color_on` | Color Controls Enabled | bool |  | Image controls |  |
| `ic_curves_on` | Curves Enabled | bool |  | Image controls |  |
| `ic_blur_on` | Blur/Sharpen Enabled | bool |  | Image controls |  |
| `ic_channel` | Channel | enum |  | Image controls | one of rgb, red, green, blue, alpha, luma |
| `ic_invert` | Invert | bool |  | Image controls |  |
| `rootframe_a` | Rootframe A | int |  | Calc |  |
| `rootframe_b` | Rootframe B | int |  | Calc |  |

Other fields (edited through `Session.set_data` / `set_track`): `postfilter`, `locked_frames`

## PointGroup (`group`)

PointGroup(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, kind: 'str' = 'object', camera_id: 'str' = '', pivot_pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), pivot_rot: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), rotation_order: 'str' = 'ZXY', pivot_parent_id: 'str' = '', solve_channels: 'str' = 'tx ty tz rx ry rz', points: 'list[Point]' = <factory>, postfilter: 'dict' = <factory>, locked_frames: 'dict' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `kind` | Group type | enum |  | Group | one of camera, object, mocap; result (read-only) |
| `camera_id` | Camera | ref |  | Group | id of a camera |
| `pivot_pos` | Pivot position | vec3 |  | Pivot |  |
| `pivot_rot` | Pivot orientation | vec3 | deg | Pivot |  |
| `rotation_order` | Rotation order | enum |  | Pivot | one of XYZ, XZY, YXZ, YZX, ZXY, ZYX |
| `pivot_parent_id` | Pivot parent | ref |  | Pivot | id of a group |
| `solve_channels` | Solved channels | str |  | Pivot |  |

Other fields (edited through `Session.set_data` / `set_track`): `points`, `postfilter`, `locked_frames`

## Point (`point`)

Point(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, color: 'str' = '#ffcc33', weight: 'float' = 1.0, passive: 'bool' = False, survey: 'str' = 'free', survey_pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), survey_weight: 'float' = 1.0, survey_source: 'str' = '', pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), solved: 'bool' = False, error_px: 'float' = 0.0, tracks: 'dict[str, Track2D]' = <factory>, errors: 'dict[str, Curve]' = <factory>, weighting: 'dict' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `color` | Colour | color |  | Display |  |
| `weight` | Weight | float |  | Solve | range 0.0 .. 100.0 |
| `passive` | Passive | bool |  | Solve |  |
| `survey` | Survey | enum |  | Survey | one of free, approximate, exact, lineup |
| `survey_pos` | Survey position | vec3 |  | Survey |  |
| `survey_weight` | Survey weight | float |  | Survey | range 0.0 .. 1000000.0 |
| `survey_source` | Survey from | str |  | Survey | result (read-only) |
| `pos` | Solved position | vec3 |  | Result | result (read-only) |
| `solved` | Solved | bool |  | Result | result (read-only) |
| `error_px` | Average error | float | px | Result | result (read-only) |

Other fields (edited through `Session.set_data` / `set_track`): `tracks`, `errors`, `weighting`

## Constraint (`constraint`)

Constraint(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, kind: 'str' = 'distance', enabled: 'bool' = True, value: 'float' = 1.0, weight: 'float' = 1.0, camera_id: 'str' = '', point_ids: 'list[str]' = <factory>, extra: 'dict[str, Any]' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `kind` | Type | enum |  | Constraint | one of distance, plane, line, camera_height, camera_axis, camera_plane, smooth |
| `enabled` | Enabled | bool |  | Constraint |  |
| `value` | Value | float |  | Constraint |  |
| `weight` | Weight | float |  | Constraint | range 0.0 .. 1000000000.0 |
| `camera_id` | Camera | ref |  | Constraint | id of a camera |

Other fields (edited through `Session.set_data` / `set_track`): `point_ids`, `extra`

## Mesh (`mesh`)

Mesh(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, source: 'str' = 'primitive:cube', display: 'str' = 'wireframe', color: 'str' = '#5ac8fa', translate: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), rotate: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), scale: 'tuple[float, float, float]' = (1.0, 1.0, 1.0), group_id: 'str' = '', survey: 'bool' = False, params: 'dict[str, float]' = <factory>, lineup: 'list[dict[str, Any]]' = <factory>, geometry: 'dict[str, Any]' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `source` | Source | str |  | Mesh |  |
| `display` | Display | enum |  | Mesh | one of wireframe, shaded, transparent, hidden |
| `color` | Colour | color |  | Mesh |  |
| `translate` | Translate | vec3 |  | Transform |  |
| `rotate` | Rotate | vec3 | deg | Transform |  |
| `scale` | Scale | vec3 |  | Transform |  |
| `group_id` | Attached to group | ref |  | Transform | id of a group |
| `survey` | Contains Survey Data | bool |  | Mesh |  |

Other fields (edited through `Session.set_data` / `set_track`): `params`, `lineup`, `geometry`
