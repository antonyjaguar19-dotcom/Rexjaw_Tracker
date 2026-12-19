import sys,json,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench','bench/probes']
import bench as B, numpy as np, cv2, bench_truth
from dataclasses import replace
from rexjaw.core.solve import solve
from rexjaw.core.solve.team import _scale,_cut,TeamReport
from rexjaw.core.solve.refine_pixels import refine_cmds
from rexjaw.core.track.sure import *
from rexjaw.core.track import data as D
for shot in ARGV[1:] or ("s2_motion_blur","s3_rolling_shutter","s1_easy"):
    R=json.load(open(f'bench/out/exp_plate_new/{shot}.json'))["result"]
    s,cid,lid,gid=B.make_session(shot)
    for n,rows in R["tracks"].items(): B.add_point(s,gid,cid,n,[r[0] for r in rows],[r[1:] for r in rows])
    opt=B.options(shot)
    pic=Pictures(lambda f:bench_truth.load(shot,f)); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8); find_shutter(pic,mo,fr); tr=SureTracker(pic,mo)
    s.project.point_finetune=0
    def rep(tag,r,t):
        s.batch("x",r.commands()); gt,sd,sc=B.score(shot,B.collect(s,cid,lid,r.report,0))
        c=sc["camera"]; print(f"{shot[:18]:18s} {tag:12s} cam {c['position_cm']['median']:.3f} max {c['position_cm']['max']:.2f} focal {sc['focal']['abs_err_mm']['median']:.4f} 3D {sc['points_3d_cm']['median']:.3f} avg {r.report.average_px:.3f} {time.time()-t:.0f}s",flush=True)
    t=time.time(); r=solve(s.project,opt); r.commands() and s.batch("x",r.commands())
    r=solve(s.project,replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))); rep("start",r,t)
    for k in range(2):
        t=time.time(); c,n=refine_cmds(s.project,tr,cid,1001,1072); s.batch("p",c)
        r=solve(s.project,replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))); rep(f"pixel {k} {n}",r,t)
