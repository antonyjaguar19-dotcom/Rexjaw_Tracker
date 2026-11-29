"""2D tracking (Phase 3): pattern, marker and corner tracking by hand-placed points.

Public entry points:

* ``TrackRun`` / ``run_tracking`` (engine): plan, execute and commit runs.
* ``TrackSettings`` and the data helpers (data): where settings, quality,
  weights, sets and masks live, and the undoable edits on them.
* ``masks``: occlusion masks. ``weights``: per-frame solver weights.
"""
from rexjaw.core.track.data import (  # noqa: F401
    LOCK_CHANNEL,
    SetTrackExtra,
    TrackSettings,
    quality_channel,
    settings_for,
    weight_channel,
)
from rexjaw.core.track.engine import ArraySource, PlateSource, TrackRun, run_tracking  # noqa: F401
from rexjaw.core.track.weights import frame_weight  # noqa: F401
