"""Parameter adjustment (Phase 7) and pivot helpers (Phase 6).

Owned by the rigging and solve-tools engineer.

- ``params``    : which camera and lens values can be adjusted, and the
                  commands that write them.
- ``search``    : brute-force, adaptive and straight searches. Every trial is a
                  full solve on a copy of the project, run in a process pool.
- ``backend``   : finds the solver (``rexjaw.core.solve``) at run time.
- ``rotations`` : Euler angles and orientation-from-points for the pivot editor.
- ``_fake_solver`` / ``_synthetic`` : test double and synthetic shots, used by
                  the tests until the real solver lands. Never used by the app
                  unless ``REXJAW_SOLVER_MODULE`` points at it.

Nothing here imports Qt. Importing this package stays light (no NumPy), so
worker processes can limit maths threads before NumPy loads.
"""
