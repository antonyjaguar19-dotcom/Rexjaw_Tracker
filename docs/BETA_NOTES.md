# RexJaw Tracker artist beta: known limits

Read this before using the beta on a production shot.

## Not supported in this beta

- **Zoom shots without lens data.** Solving an animated focal from the tracks
  alone is not reliable: on QA's synthetic zoom the focal came out up to 38 %
  low, with the camera several metres off. When this happens the solver warns
  "zoom focal is poorly determined and cannot be trusted". Do not deliver such
  a camera. On the farm, `rexjaw solve` prints every warning to stderr, and
  `--fail-on-warning` makes such a solve exit 5. Set the focal curve from lens metadata and lock it, or add survey
  points or constraints.

## Known limits

- **Rolling shutter on a constant pan.** The readout time cannot be measured
  when the camera pans at a steady rate. The solver warns when the readout
  ends on its bound. Enter the readout from the camera's data sheet instead.
- **Tracker on a marker turning edge-on.** A point can keep tracking for a
  stretch after its marker turns away from the camera, drifting by 3 to 6 px.
  Review tracks and mark those frames invalid. The solver's outlier warnings
  usually flag them.

## Before shipping beyond the beta

- Lens distortion uses LDPK. Written confirmation of the licence from
  Science-D-Visions must be filed in `docs/THIRD_PARTY.md`.
