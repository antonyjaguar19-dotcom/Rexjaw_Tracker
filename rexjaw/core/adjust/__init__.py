"""Parameter adjustment (Phase 7) and pivot helpers (Phase 6).

Owned by the rigging and solve-tools engineer.

- ``params``    : which camera and lens values can be adjusted, and the
                  commands that write them.
- ``search``    : brute-force, adaptive and straight searches. Every trial is a
                  full solve on a copy of the project, run in a process pool.
- ``backend``   : finds the solver (``rexjaw.core.solve``) at run time.
- ``rotations`` : Euler angles and orientation-from-points for the pivot editor.
- ``_worker``    : the process-pool side (one maths thread per process).

Nothing here imports Qt. Importing this package stays light (no NumPy), so
worker processes can limit maths threads before NumPy loads.
"""
