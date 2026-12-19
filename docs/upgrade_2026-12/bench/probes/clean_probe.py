import sys,json,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench']
import bench as B, numpy as np
from dataclasses import replace
from rexjaw.core.solve import solve
shots=ARGV[1:] or B.ALL[:3]
for shot in shots:
    R=json.load(open(f'bench/out/exp_plate_new/{shot}.json'))["result"]
    s,cid,lid,gid=B.make_session(shot)
    for n,rows in R["tracks"].items(): B.add_point(s,gid,cid,n,[r[0] for r in rows],[r[1:] for r in rows])
    opt=B.options(shot)
    def rep(tag,r,t):
        s.batch("x",r.commands()); gt,sd,sc=B.score(shot,B.collect(s,cid,lid,r.report,0))
        c=sc["camera"]; print(f"{shot[:18]:18s} {tag:22s} cam {c['position_cm']['median']:.3f} max {c['position_cm']['max']:.2f} rot {c['rotation_deg']['median']:.4f} focal {sc['focal']['abs_err_mm']['median']:.4f} 3D {sc['points_3d_cm']['median']:.3f} avg {r.report.average_px:.3f} {time.time()-t:.0f}s",flush=True)
    t=time.time(); r=solve(s.project,opt); rep("first",r,t)
    for k in range(2):
        e=np.concatenate([c.values for p in s.project.points() for c in p.errors.values()]); m=float(np.median(e))
        for loss,f in (("cauchy",3),):
            t=time.time(); r=solve(s.project,replace(opt,refine=True,robust_loss=loss,robust_scale_px=max(.02,f*m))); rep(f"{k} {loss} {f*m:.3f}",r,t)
