"""Fair test: camera error over many random selections of 60 % of the points, before and after."""
import sys,json,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench','bench/probes']
import bench as B, numpy as np, bench_truth
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from rexjaw.core.solve import solve
from rexjaw.core.solve.team import _scale
import rexjaw.core.solve.refine_pixels as RP
import rexjaw.core.track.sure as SU
from rexjaw.core.track.sure import *
from rexjaw.core.track import data as D
fr=list(range(1001,1073))
def one(a):
    shot,tracks,seed=a
    rng=np.random.default_rng(seed); names=sorted(tracks); names=[n for n in names if rng.random()<.6]
    s,cid,lid,gid=B.make_session(shot); s.project.point_finetune=0
    for n in names: B.add_point(s,gid,cid,n,[r[0] for r in tracks[n]],[r[1:] for r in tracks[n]])
    opt=B.options(shot)
    r=solve(s.project,opt); s.batch("x",r.commands())
    for _ in range(2):
        r=solve(s.project,replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))); s.batch("x",r.commands())
    return B.score(shot,B.collect(s,cid,lid,r.report,0))[2]["camera"]["position_cm"]["median"]
if __name__=="__main__":
  for shot in ARGV[1:]:
    R=json.load(open(f'bench/out/exp_plate_new/{shot}.json'))["result"]
    sets={"tracks":R["tracks"]}
    s,cid,lid,gid=B.make_session(shot)
    for n,rows in R["tracks"].items(): B.add_point(s,gid,cid,n,[r[0] for r in rows],[r[1:] for r in rows])
    opt=B.options(shot); pic=Pictures(lambda f:bench_truth.load(shot,f)); mo=PictureMotion(1920,1080); mo.measure(fr,pic.small8); find_shutter(pic,mo,fr)
    s.project.point_finetune=0
    r=solve(s.project,opt); s.batch("x",r.commands()); r=solve(s.project,replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))); s.batch("x",r.commands())
    for tag,win in (("pixel",.35),("pixel flat window",9)):
        SU.WINDOW=win; tr=SureTracker(pic,mo); c,_=RP.refine_cmds(s.project,tr,cid,1001,1072); s.batch("p",c)
        sets[tag]={p.name:[[int(f),*map(float,q)] for f,q,v in zip(*(lambda t:(t.frames,t.xy,t.valid))(D.track_of(p,cid))) if v] for p in s.project.points()}
        s.undo()
    with ProcessPoolExecutor(6) as ex:
        for tag,t in sets.items():
            e=np.array(list(ex.map(one,[(shot,t,k) for k in range(12)]))); print(f"{shot[:18]:18s} {tag:18s} camera cm: mean {e.mean():.3f} median {np.median(e):.3f} worst {e.max():.3f}",flush=True)
