import sys,json,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench','bench/probes']
import bench as B, numpy as np, bench_truth
from scipy.optimize import least_squares
from dataclasses import replace
from rexjaw.core.solve import solve
from rexjaw.core.solve.team import _scale
import rexjaw.core.solve.refine_pixels as RP
import rexjaw.core.track.sure as SU
from rexjaw.core.track.sure import *
from rexjaw.core.track import data as D
fr=list(range(1001,1073))
for shot in ARGV[1:]:
    R=json.load(open(f'bench/out/exp_plate_new/{shot}.json'))["result"]
    gt,_=bench_truth.plate_truth(shot)
    def quality(tag):
        E=[];T=[]
        for p in s.project.points():
            t=D.track_of(p,cid); m=t.valid
            if not p.solved or m.sum()<12: continue
            F=t.frames[m].astype(int); xy=t.xy[m]
            X0=sdw.get(p.name)
            if X0 is None: continue
            fun=lambda X:np.concatenate([gt.project(int(f),X[None])[0]-q for f,q in zip(F[::3],xy[::3])])
            r=least_squares(fun,X0,loss="soft_l1",f_scale=.05,diff_step=1e-6)
            e=np.array([q-gt.project(int(f),r.x[None])[0] for f,q in zip(F,xy)]); n=np.hypot(*e.T)
            E.append(np.median(n)); T.append(np.abs(np.polyfit((F-F.mean())/36,e,1)[0]).max())
        print(f"{shot[:16]:16s} {tag:26s} residual to true camera: median point {np.median(E):.4f} p75 {np.percentile(E,75):.4f} p90 {np.percentile(E,90):.4f} px; slow drift {np.median(T):.4f}",flush=True)
    sdw={d["id"]:np.array(d["world"]) for d in bench_truth.plate_truth(shot)[1].values()}
    s,cid,lid,gid=B.make_session(shot)
    for n,rows in R["tracks"].items(): B.add_point(s,gid,cid,n,[r[0] for r in rows],[r[1:] for r in rows])
    opt=B.options(shot); pic=Pictures(lambda f:bench_truth.load(shot,f)); mo=PictureMotion(1920,1080); mo.measure(fr,pic.small8); find_shutter(pic,mo,fr)
    s.project.point_finetune=0
    r=solve(s.project,opt); s.batch("x",r.commands())
    ro=lambda:replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))
    r=solve(s.project,ro()); s.batch("x",r.commands()); quality("tracks")
    for tag,box,win in (("pixel 31 w.35",31,.35),("pixel 21 w.35",21,.35),("pixel 31 w9",31,9)):
        SU.WINDOW=win; tr=SureTracker(pic,mo,(box,box))
        c,n=RP.refine_cmds(s.project,tr,cid,1001,1072); s.batch("p",c); quality(tag)
        r=solve(s.project,ro()); s.batch("x",r.commands()); _,_,sc=B.score(shot,B.collect(s,cid,lid,r.report,0)); print("      camera",round(sc["camera"]["position_cm"]["median"],3))
        s.undo(); s.undo()
