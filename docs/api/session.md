# Session (`rexjaw.api`)

Public Python API of RexJaw Tracker.

The UI calls exactly these methods, so anything an artist can do in the UI can
also be scripted.

    from rexjaw.api import Session
    s = Session()
    lens = s.add_lens(focal_mm=35)
    cam = s.add_camera(lens_id=lens.id)
    grp = s.add_group("camera", camera_id=cam.id)
    s.add_point(grp.id)
    s.save("shot.rjt")

## class Session

One open project with its undo history and file path.

### `add_camera(self, name: 'str' = '', **attrs: 'Any') -> 'Camera'`

Add a Camera. `attrs` are Camera attributes (lens_id, first_frame, width...). Undoable.

### `add_constraint(self, kind: 'str' = 'distance', point_ids: 'Iterable[str]' = (), name: 'str' = '', **attrs: 'Any') -> 'Constraint'`

Add a solver Constraint of `kind` on the given points. Undoable.

### `add_group(self, kind: 'str' = 'object', name: 'str' = '', **attrs: 'Any') -> 'PointGroup'`

Add a point group of `kind` camera, object or mocap. Undoable.

### `add_lens(self, name: 'str' = '', **attrs: 'Any') -> 'Lens'`

Add a Lens. `attrs` are Lens attributes (focal_mm=35, model=...). Undoable.

### `add_mesh(self, source: 'str' = 'primitive:cube', name: 'str' = '', **attrs: 'Any') -> 'Mesh'`

Add a Mesh from a file path or "primitive:<cube|plane|...>". Undoable.

### `add_point(self, group_id: 'str', name: 'str' = '', **attrs: 'Any') -> 'Point'`

Add a Point to the group `group_id`. Undoable.

### `adopt(self, project: 'Project', path: 'str | os.PathLike | None' = None, dirty: 'bool' = True) -> 'None'`

Take over a project loaded elsewhere (crash recovery).

### `batch(self, label: 'str', commands: 'Iterable[Command]') -> 'None'`

Run many commands as one undo step (a solve writing all its results).

### `dirty` (property)

True when the project has changes since the last save or open.

### `find(self, node_id: 'str') -> 'Node'`

The node with this id (KeyError if there is none).

### `new(self) -> 'None'`

Start an empty project (no file path, empty undo history).

### `open(self, path: 'str | os.PathLike') -> 'None'`

Open a project file (.rjt and its .npz sidecar); clears the undo history.

### `redo(self) -> 'bool'`

Redo the last undone step. Returns False when there is nothing to redo.

### `remove(self, node_ids: 'Iterable[str]') -> 'None'`

Remove nodes as one undo step. References to them are cleared.

### `run(self, cmd: 'Command') -> 'Command'`

Run one Command as an undo step and return it.

### `save(self, path: 'str | os.PathLike | None' = None) -> 'Path'`

Save to `path`, or to the current path. Returns the path written.

### `set_attr(self, node_id: 'str', attr: 'str', value: 'Any') -> 'None'`

Set one attribute of a node (validated by its AttrSpec). Undoable.

### `set_attrs(self, edits: 'Iterable[tuple[str, str, Any]]', label: 'str' = 'Edit') -> 'None'`

Several (node_id, attr, value) edits as one undo step.

### `set_curve(self, node_id: 'str', channel: 'str', curve: 'Curve | None') -> 'None'`

Set (or with None remove) the animation Curve of a node's channel. Undoable.

### `set_data(self, node_id: 'str', field: 'str', value: 'Any', label: 'str' = '') -> 'None'`

Set a non-attribute field of a node (lens distortion dict, lineup, errors...). Undoable.

### `set_footage(self, camera_id: 'str', path: 'str', colorspace: 'str' = '') -> "'Sequence'"`

Point a camera at an image sequence (any frame of it, or a #### pattern).

Sets footage, first and last frame, and the input colour space if given,
as one undo step.

### `set_locked(self, node_id: 'str', channels: 'Iterable[str]', locked: 'bool' = True) -> 'None'`

Lock or unlock channels against the solver and curve filters. Undoable.

### `set_track(self, point_id: 'str', camera_id: 'str', track: 'Track2D | None', label: 'str' = 'Edit track') -> 'None'`

Set (or with None remove) a point's 2D Track2D in one camera. Undoable.

### `subscribe(self, fn: 'Callable[[], None]') -> 'None'`

Call fn after every change (edit, undo, redo, new, open, save).

### `undo(self) -> 'bool'`

Undo the last step. Returns False when there is nothing to undo.

### `unsubscribe(self, fn: 'Callable[[], None]') -> 'None'`

Remove a previously registered change listener.
