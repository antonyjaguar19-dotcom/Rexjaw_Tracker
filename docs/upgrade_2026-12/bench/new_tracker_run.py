"""The benchmark's run of the new tracker, from the same seeds as the classic one."""
from __future__ import annotations

import json


def track_new(s, cid, lid, gid, shot, folder, frames, opts, prog):
    from __main__ import ARGS, FIRST, LAST, add_point
    from rexjaw.core.track import data as D
    from rexjaw.core.track.engine import ArraySource
    from rexjaw.core.track.sure_run import SureRun

    seeds = json.loads((folder / "seeds.json").read_text())
    src = ArraySource(frames)
    ids = [add_point(s, gid, cid, sd["id"], [sd["frame"]], [(sd["x"], sd["y"])], keyed=[True]) for sd in seeds]
    s.batch("boxes", D.set_point_settings_cmds(s.project, ids, pattern_w=31.0, pattern_h=31.0))
    run = SureRun.prepare(s.project, cid, ids, "both", FIRST, FIRST, LAST)
    run.execute(src, progress=lambda d: prog(d["done"], d["total"] * 1.0001, d.get("what", "Tracking")))
    s.batch(run.label, run.commands(s.project))
    print(f"   shutter {run.shutter:.2f}")
    if not ARGS.no_solve and not ARGS.no_team:
        from rexjaw.core.solve.team import track_and_solve

        r, rep = track_and_solve(s.project, next(iter(run.trackers.values())), cid, opts, FIRST, LAST,
                                 progress=lambda a, t: prog(a, 1.0001, t))
        s.batch("Track and Solve", r.commands())
        print("  ", rep.text(), rep.rounds)
        return r
    return None
