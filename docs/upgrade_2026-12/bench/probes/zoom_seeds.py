import sys,time
sys.path[:0]=['build/tests','build']
import numpy as np, solve_qa_shots as Q
from test_solve_qa_fixes import camera_vs_truth
from rexjaw.core.solve import SolveOptions, solve
for noise,n in ((.3,36),(.3,120),(.1,36),(.03,36),(.03,120)):
  F=[];P=[];W=0
  for seed in range(4):
    s,t,_=Q.project("zoom",focal_factor=.8,noise=noise,seed=seed,n_points=n)
    r=solve(s.project,SolveOptions(solve_focal=True,animated_focal=True)); Q.apply(s,r)
    dp,dr,df=camera_vs_truth(s,t,s.project.cameras[0].name); F.append(100*df.max()); P.append(dp.max()); W+=bool(r.report.warnings)
  print(f"noise {noise} points {n}: focal max err % {np.round(F,2)} pos max cm {np.round(P,1)} warned {W}/4",flush=True)
