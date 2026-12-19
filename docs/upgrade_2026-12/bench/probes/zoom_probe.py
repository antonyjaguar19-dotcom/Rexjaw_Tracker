import sys,time
sys.path[:0]=['build/tests','build']
import numpy as np, solve_qa_shots as Q
from test_solve_qa_fixes import camera_vs_truth
from rexjaw.core.solve import SolveOptions, solve
for noise in (None,0.05):
  for ff in (1.0,.7,1.4):
    kw={} if noise is None else {"noise":noise}
    try: s,t,_=Q.project("zoom",focal_factor=ff,**kw)
    except TypeError as e: print("no noise arg",e); break
    t0=time.time(); r=solve(s.project,SolveOptions(solve_focal=True,animated_focal=True)); Q.apply(s,r)
    dp,dr,df=camera_vs_truth(s,t,s.project.cameras[0].name)
    print(f"noise {noise} start x{ff}: px {r.report.average_px:.3f} pos {dp.mean():.2f}/{dp.max():.2f} cm rot {dr.max():.3f} focal mean {100*df.mean():.2f}% max {100*df.max():.2f}% {time.time()-t0:.0f}s", [w[:60] for w in r.report.warnings], [m for m in r.report.messages if 'zoom check' in m],flush=True)
