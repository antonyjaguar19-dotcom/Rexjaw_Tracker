# Scene model (`rexjaw.core.scene`)

Scene model: project, cameras, lenses, point groups, points.

Every editable value on a node is described by an AttrSpec, so the attribute
editor and the SetAttr command can work on any node without special cases.
Pure Python and NumPy; no Qt.

Coordinates, units and channel names: see docs/CONVENTIONS.md.

## Lens (`lens`)

Lens(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, model: 'str' = 'none', focal_mm: 'float' = 35.0, focus_m: 'float' = 10.0, center_offset: 'tuple[float, float]' = (0.0, 0.0), squeeze: 'float' = 1.0, dynamic_mode: 'str' = 'focal_focus', distortion: 'dict[str, float]' = <factory>, dynamic: 'dict[str, Any]' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `model` | Distortion model | enum |  | Lens | one of none, classic, radial_standard_deg4, radial_fisheye_deg8, anamorphic_standard_deg4, anamorphic_deg6, anamorphic_rescaled_deg4 |
| `focal_mm` | Focal length | float | mm | Lens | range 0.1 .. 5000 |
| `focus_m` | Focus distance | float | m | Lens | range 0.01 .. 1000000.0 |
| `center_offset` | Lens centre offset | vec2 | mm | Lens |  |
| `squeeze` | Anamorphic squeeze | float |  | Lens | range 0.1 .. 4.0 |
| `dynamic_mode` | Dynamic Lens Distortion | enum |  | Lens | one of off, focal, focus, focal_focus |

Other fields (edited through `Session.set_data` / `set_track`): `distortion`, `dynamic`

## Camera (`camera`)

Camera(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, kind: 'str' = 'sequence', lens_id: 'str' = '', rotation_order: 'str' = 'ZXY', stereo_partner_id: 'str' = '', footage: 'str' = '', input_colorspace: 'str' = '', width: 'int' = 0, height: 'int' = 0, layer: 'str' = '', first_frame: 'int' = 1, last_frame: 'int' = 100, fps: 'float' = 24.0, frame_offset: 'int' = 0, sync_rate: 'float' = 1.0, interocular: 'float' = 6.5, convergence: 'float' = 0.0, filmback: 'tuple[float, float]' = (36.0, 24.0), pixel_aspect: 'float' = 1.0, rolling_shutter: 'bool' = False, rs_readout: 'float' = 0.0, ic_exposure: 'float' = 0.0, ic_gamma: 'float' = 1.0, ic_contrast: 'float' = 1.0, ic_saturation: 'float' = 1.0, ic_sharpen: 'float' = 0.0, ic_channel: 'str' = 'rgb', ic_invert: 'bool' = False, ic_red: 'float' = 0.0, ic_green: 'float' = 0.0, ic_blue: 'float' = 0.0, ic_brightness: 'float' = 0.0, ic_curve: 'str' = '', ic_chroma: 'str' = '', ic_chroma_tol: 'float' = 0.15, ic_chroma_on: 'bool' = True, ic_chroma_invert: 'bool' = False, ic_chroma_contrast: 'float' = 0.0, ic_color_on: 'bool' = True, ic_curves_on: 'bool' = False, ic_blur_on: 'bool' = True, rootframe_a: 'int' = -2147483648, rootframe_b: 'int' = -2147483648, enabled: 'bool' = True, weight: 'float' = 1.0, calc_range_on: 'bool' = False, calc_range: 'tuple[float, float]' = (0.0, 0.0), proxy: 'str' = 'off', frame_step: 'int' = 1, frame_number_base: 'int' = 0, shutter_angle: 'float' = 180.0, image_type: 'str' = 'auto', exr_import: 'str' = 'display_window', sxr_import: 'str' = 'left', bw_points: 'tuple[float, float]' = (0.0, 1.0), gamma_8bit: 'float' = 1.0, softclip: 'float' = 0.0, llc_enabled: 'bool' = False, llc_resolution: 'tuple[float, float]' = (1920.0, 1080.0), llc_hangle: 'float' = 90.0, focal_mode: 'str' = 'fixed', focus_mode: 'str' = 'from_lens', grid_color: 'str' = 'white', grid_columns: 'int' = 9, grid_rows: 'int' = 7, snap_mode: 'str' = 'corner', snap_noise: 'float' = 0.2, pos_constraint: 'str' = 'none', constraint_axis: 'str' = 'y', force_path_y: 'bool' = False, at_points: 'int' = 40, at_min_length: 'int' = 15, at_interval: 'int' = 10, at_search_pct: 'float' = 5.0, at_pattern_pct: 'float' = 2.0, at_min_dist_pct: 'float' = 5.0, at_sensitivity: 'float' = 0.5, at_luma: 'bool' = False, spline_mask_on: 'bool' = True, spline_mask_invert: 'bool' = False, image_mask_on: 'bool' = False, image_mask_invert: 'bool' = False, mask_footage: 'str' = '', mask_start: 'int' = 1, mask_end: 'int' = 100, mask_step: 'int' = 1, mask_type: 'str' = 'auto', sync_mode: 'str' = 'independent', sync_constraints: 'str' = 'none', mirror_points: 'bool' = False, adjust_timeshift: 'bool' = False, stereo_mode: 'str' = 'mono', stereo_policy: 'str' = 'converged', stereo_side: 'str' = 'left', vertical_shift: 'float' = 0.0, depth_shift: 'float' = 0.0, rs_adjust: 'bool' = False, rs_content_distance: 'float' = 0.0, ic_enabled: 'str' = 'on', postfilter: 'dict' = <factory>, locked_frames: 'dict' = <factory>)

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
| `fps` | Frame rate | float |  | Footage | range 0.1 .. 1000 |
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
| `ic_chroma` | Chroma Key | str |  | Image controls |  |
| `ic_chroma_tol` | Chroma Key Tolerance | float |  | Image controls | range 0.001 .. 2.0 |
| `ic_chroma_on` | Chroma Key Enabled | bool |  | Image controls |  |
| `ic_chroma_invert` | Chroma Key Mask Inverted | bool |  | Image controls |  |
| `ic_chroma_contrast` | Chroma Key Contrast | float |  | Image controls | range 0.0 .. 1.0 |
| `enabled` | Camera Enabled | bool |  | Camera |  |
| `weight` | Weight | float |  | Camera | range 0.0 .. 1000.0 |
| `calc_range_on` | Frame Range Calculation | bool |  | Camera |  |
| `calc_range` | Frame Range | vec2 |  | Camera |  |
| `proxy` | Proxy Footage | enum |  | Footage | one of off, 1:2, 1:4, 1:8 |
| `footage_pattern` | Pattern | str |  | Footage | result (read-only) |
| `frame_step` | Step | int |  | Footage | range 1 .. 1000 |
| `frame_number_base` | First Frame is Frame | int |  | Footage | range -10000000.0 .. 10000000.0 |
| `shutter_angle` | Shutter Angle | float |  | Footage | range 0.0 .. 360.0 |
| `image_type` | Image Type | enum |  | Footage | one of auto, openexr, dpx, cineon, tiff, jpeg, png, sxr |
| `exr_import` | OpenEXR Import | enum |  | Footage | one of display_window, data_window |
| `sxr_import` | SXR Import | enum |  | Footage | one of left, right |
| `bw_points` | Black/White | vec2 |  | 8 Bit |  |
| `gamma_8bit` | Gamma | float |  | 8 Bit | range 0.05 .. 10.0 |
| `softclip` | Softclip | float |  | 8 Bit | range 0.0 .. 1.0 |
| `llc_enabled` | Long-Lat Conversion | bool |  | Long-Lat |  |
| `llc_resolution` | Resolution | vec2 | px | Long-Lat |  |
| `llc_hangle` | Horizontal Angle | float | deg | Long-Lat | range 1.0 .. 360.0 |
| `focal_mode` | Focal Length | enum |  | Lens | one of fixed, animated, from_lens |
| `focus_mode` | Focus Distance | enum |  | Lens | one of fixed, animated, from_lens |
| `grid_color` | Grid Color | enum |  | Distortion Grid | one of white, red, green, blue, yellow, black |
| `grid_columns` | Number of Columns | int |  | Distortion Grid | range 2 .. 200 |
| `grid_rows` | Number of Rows | int |  | Distortion Grid | range 2 .. 200 |
| `snap_mode` | Matrix Snapping Mode | enum |  | Distortion Grid | one of corner, edge, off |
| `snap_noise` | Snapping Noise Limit | float |  | Distortion Grid | range 0.0 .. 1.0 |
| `pos_constraint` | Positional Camera Constraint | enum |  | Constraints | one of none, fixed, nodal, line, plane |
| `constraint_axis` | Constraint Orientation | enum |  | Constraints | one of x, y, z |
| `force_path_y` | Force Camera Path to Y | bool |  | Constraints |  |
| `lock_tx` | Lock X Position Channel | bool |  | Constraints |  |
| `lock_ty` | Lock Y Position Channel | bool |  | Constraints |  |
| `lock_tz` | Lock Z Position Channel | bool |  | Constraints |  |
| `lock_rx` | Lock X Rotation Channel | bool |  | Constraints |  |
| `lock_ry` | Lock Y Rotation Channel | bool |  | Constraints |  |
| `lock_rz` | Lock Z Rotation Channel | bool |  | Constraints |  |
| `at_points` | Active Points/Frame | int |  | Autotracking | range 1 .. 5000 |
| `at_min_length` | Minimum Track Length | int |  | Autotracking | range 2 .. 1000000.0 |
| `at_interval` | Search Interval | int |  | Autotracking | range 1 .. 1000 |
| `at_search_pct` | Search Area Size (%) | float |  | Autotracking | range 0.5 .. 50 |
| `at_pattern_pct` | Pattern Size (%) | float |  | Autotracking | range 0.2 .. 20 |
| `at_min_dist_pct` | Minimum Distance (%) | float |  | Autotracking | range 0.1 .. 50 |
| `at_sensitivity` | Tracking Sensitivity | float |  | Autotracking | range 0.0 .. 1.0 |
| `at_luma` | Compensate Luminance Changes | bool |  | Autotracking |  |
| `spline_mask_on` | Spline Mask Enabled | bool |  | Autotracking Masks |  |
| `spline_mask_invert` | Invert Spline Mask | bool |  | Autotracking Masks |  |
| `image_mask_on` | Image Mask Enabled | bool |  | Autotracking Masks |  |
| `image_mask_invert` | Invert Image Mask | bool |  | Autotracking Masks |  |
| `mask_footage` | Mask Footage | str |  | Autotracking Masks |  |
| `mask_start` | Start | int |  | Autotracking Masks | range -10000000.0 .. 10000000.0 |
| `mask_end` | End | int |  | Autotracking Masks | range -10000000.0 .. 10000000.0 |
| `mask_step` | Step | int |  | Autotracking Masks | range 1 .. 1000 |
| `mask_type` | Image Type | enum |  | Autotracking Masks | one of auto, alpha, luma |
| `sync_mode` | Camera is | enum |  | Synchronization | one of independent, primary, secondary |
| `sync_constraints` | Constraints | enum |  | Synchronization | one of none, position, rotation, position_rotation |
| `mirror_points` | Mirror Points | bool |  | Synchronization |  |
| `adjust_timeshift` | Adjust Timeshift | bool |  | Synchronization |  |
| `stereo_mode` | Camera is | enum |  | Stereo | one of mono, primary, secondary |
| `stereo_policy` | Rotation Policy | enum |  | Stereo | one of parallel, converged, free |
| `stereo_side` | Orientation | enum |  | Stereo | one of left, right |
| `vertical_shift` | Vertical Shift | float |  | Stereo |  |
| `depth_shift` | Depth Shift | float |  | Stereo |  |
| `rs_adjust` | Adjust | bool |  | Sensor |  |
| `rs_content_distance` | Content Distance | float |  | Sensor | range 0.0 .. 1000000000.0 |
| `ic_enabled` | Image Controls | enum |  | Image controls | one of on, off |
| `rootframe_a` | Rootframe A | int |  | Calc |  |
| `rootframe_b` | Rootframe B | int |  | Calc |  |

Other fields (edited through `Session.set_data` / `set_track`): `postfilter`, `locked_frames`

## PointGroup (`group`)

PointGroup(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, kind: 'str' = 'object', camera_id: 'str' = '', pivot_pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), pivot_rot: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), rotation_order: 'str' = 'ZXY', pivot_parent_id: 'str' = '', solve_channels: 'str' = 'tx ty tz rx ry rz', points: 'list[Point]' = <factory>, postfilter: 'dict' = <factory>, locked_frames: 'dict' = <factory>, enabled: 'bool' = True, auto_rootframes: 'bool' = True, affect_synced: 'bool' = True, invert_hint: 'bool' = False, invert_near_id: 'str' = '', invert_far_id: 'str' = '', overall_motion: 'str' = 'off', motion_point_ids: 'str' = '')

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
| `enabled` | Point Group Enabled | bool |  | Group |  |
| `auto_rootframes` | Autom. Determine Rootframes | bool |  | Group |  |
| `affect_synced` | Affect Calculation of Synced Cameras | bool |  | Group |  |
| `invert_hint` | Invert Point Cloud Hint Enabled | bool |  | Invert |  |
| `invert_near_id` | Near Point | str |  | Invert |  |
| `invert_far_id` | Far Point | str |  | Invert |  |
| `overall_motion` | Overall Motion Extraction | enum |  | Mocap | one of off, three_points |
| `motion_point_ids` | Motion Points | str |  | Mocap |  |

Other fields (edited through `Session.set_data` / `set_track`): `points`, `postfilter`, `locked_frames`

## Point (`point`)

Point(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, color: 'str' = '#ff3333', weight: 'float' = 1.0, passive: 'bool' = False, survey: 'str' = 'free', survey_pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), survey_weight: 'float' = 1.0, survey_source: 'str' = '', pos: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), solved: 'bool' = False, error_px: 'float' = 0.0, tracks: 'dict[str, Track2D]' = <factory>, errors: 'dict[str, Curve]' = <factory>, weighting: 'dict' = <factory>, color3d: 'str' = 'green', triangulation: 'str' = 'default', survey_radius: 'float' = 10.0, infinite: 'bool' = False, valid_mode: 'str' = 'inside_frame', mocap_zfilter: 'float' = 2.0)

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
| `color3d` | 3D Point Color | enum |  | Display | one of same, red, green, blue, yellow, black, white, gray, purple, cyan, light_red, light_green, light_blue |
| `triangulation` | Triangulation Behaviour | enum |  | Solve | one of default, strict, loose |
| `survey_radius` | Approx. Survey Radius | float |  | Survey | range 0.0 .. 1000000000.0 |
| `infinite` | Infinitely Distant | bool |  | Solve |  |
| `valid_mode` | Valid | enum |  | Solve | one of inside_fov, inside_frame, always |
| `mocap_zfilter` | Mocap Z-Depth Filter | float |  | Solve | range 0.0 .. 1000000000.0 |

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

Mesh(id: 'str' = <factory>, name: 'str' = '', curves: 'dict[str, Curve]' = <factory>, locked: 'set[str]' = <factory>, source: 'str' = 'primitive:cube', visible: 'bool' = True, color: 'str' = '#5ac8fa', translate: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), rotate: 'tuple[float, float, float]' = (0.0, 0.0, 0.0), scale: 'tuple[float, float, float]' = (1.0, 1.0, 1.0), group_id: 'str' = '', survey: 'bool' = False, reference_only: 'bool' = False, inherit_positions: 'bool' = False, full_res: 'bool' = True, performance: 'bool' = False, quality: 'int' = 100, proxy: 'str' = 'off', alpha: 'float' = 1.0, vertex_colors: 'bool' = False, texture_mapping: 'str' = 'none', uv_map: 'str' = '', show_points: 'bool' = False, show_lines: 'bool' = True, show_polygons: 'bool' = True, hidden_lines: 'bool' = True, culling: 'str' = 'off', snap_to_point: 'bool' = False, snap_point_id: 'str' = '', params: 'dict[str, float]' = <factory>, lineup: 'list[dict[str, Any]]' = <factory>, geometry: 'dict[str, Any]' = <factory>)

| Attribute | Label | Type | Unit | Group | Notes |
| --- | --- | --- | --- | --- | --- |
| `name` | Name | str |  | General |  |
| `source` | Source | str |  | Mesh |  |
| `visible` | Show 3D Model | bool |  | Mesh |  |
| `color` | Colour | color |  | Mesh |  |
| `translate` | Translate | vec3 |  | Transform |  |
| `rotate` | Rotate | vec3 | deg | Transform |  |
| `scale` | Scale | vec3 |  | Transform |  |
| `group_id` | Attached to group | ref |  | Transform | id of a group |
| `survey` | Contains Survey Data | bool |  | Mesh |  |
| `reference_only` | Is Reference Only | bool |  | Mesh |  |
| `inherit_positions` | Inherit Positions From Regular Points | bool |  | Mesh |  |
| `performance` | Performance Rendering | bool |  | Mesh |  |
| `full_res` | Keep Full Resolution | bool |  | Mesh |  |
| `quality` | Rendering Quality | int |  | Mesh | range 1 .. 100 |
| `proxy` | Proxy Geometry | enum |  | Mesh | one of off, bounding_box, points |
| `alpha` | Alpha | float |  | Rendering | range 0.0 .. 1.0 |
| `vertex_colors` | Per Vertex Colors | bool |  | Rendering |  |
| `texture_mapping` | Texture Mapping | enum |  | Rendering | one of none, uv, camera_projection |
| `uv_map` | UV Map | str |  | Rendering |  |
| `show_points` | Show Points | bool |  | Rendering |  |
| `show_lines` | Show Lines | bool |  | Rendering |  |
| `show_polygons` | Show Polygons | bool |  | Rendering |  |
| `hidden_lines` | Hidden Lines | bool |  | Rendering |  |
| `culling` | Backface Culling | enum |  | Rendering | one of off, back, front |
| `snap_to_point` | Snap To Point | bool |  | Snapping |  |
| `snap_point_id` | Snap Point | str |  | Snapping |  |

Other fields (edited through `Session.set_data` / `set_track`): `params`, `lineup`, `geometry`
