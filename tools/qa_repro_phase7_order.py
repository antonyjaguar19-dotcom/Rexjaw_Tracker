"""Phase 7 flake repro: the brute-force gate result depends on trial completion order.

local_quadratic() picks the trials nearest the best with an unstable argsort over
many tied distances, so which trials it fits depends on the order the process pool
returned them in (CPU load). This script replays the gate with the trials in index
order and in six shuffled orders.  Usage: python tools/qa_repro_phase7_order.py
"""
import random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from rexjaw.core.adjust import search
from rexjaw.core.adjust.search import AdjustSettings, ParamRange, run_adjustment
from test_phase7_shot import DIST, TRUE_DIST, TRUE_FOCAL, make_shot

if __name__ == "__main__":
    s, _ = make_shot()
    lens = s.project.lenses[0]
    fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
    orig = search.local_quadratic
    for mode in ["index"] + [f"shuffle{i}" for i in range(6)]:
        rng = random.Random(mode)
        def lq(trials, *a, **k):
            t = sorted(trials, key=lambda t: t.index)
            if mode != "index":
                rng.shuffle(t)          # emulate a different process completion order
            return orig(t, *a, **k)
        search.local_quadratic = lq
        st = AdjustSettings([ParamRange(fk, 30.0, 20.0, 60.0, 21), ParamRange(dk, 0.0, -0.1, 0.1, 9)], mode="brute")
        res = run_adjustment(s.project, st)
        b = res.best
        ok = abs(b.values[fk] - TRUE_FOCAL) < 0.2 and abs(b.values[dk] - TRUE_DIST) < 0.05 * TRUE_DIST
        print(f"{mode:9s} trials {len(res.trials):3d} focal {b.values[fk]:.4f} dist {b.values[dk]:.5f} "
              f"err {b.error:.5f} gate {'PASS' if ok else 'FAIL'}", flush=True)
