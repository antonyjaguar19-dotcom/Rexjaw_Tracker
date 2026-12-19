"""Are the frames marked weak the ones that are really off? Whole shots, and the same shots
with a stretch damaged: few points, points in one corner, or points that slipped."""
import sys,json,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench','bench/probes']
import bench as B, numpy as np
from dataclasses import replace
from rexjaw.core.solve import solve
from rexjaw.core.solve.team import _scale
from rexjaw.core.solve.confidence import check
lo,hi=1030,1040
def main():
  for shot in ARGV[1:] or ("s1_easy","s2_motion_blur","s3_rolling_shutter","s5_anim_focal"):
    R=json.load(open(f'bench/out/exp_plate_new/{shot}.json'))["result"]["tracks"]
    for kind in ("whole","few","corner","slip"):
      rng=np.random.default_rng(3); tr={n:[list(r) for r in v] for n,v in R.items()}
      on={n for n,v in tr.items() if any(lo<=r[0]<=hi for r in v)}
      if kind=="few":
          keep=set(rng.permutation(sorted(on))[:7]); tr={n:[r for r in v if n in keep or not lo<=r[0]<=hi] for n,v in tr.items()}
      if kind=="corner":
          at={n:np.array(next(r for r in v if r[0]>=lo)[1:]) for n,v in tr.items() if n in on and any(r[0]>=lo for r in v)}
          c=np.median(list(at.values()),0)*[1.3,1]; keep=set(sorted(at,key=lambda n:np.hypot(*(at[n]-c)))[:9]); tr={n:[r for r in v if n in keep or not lo<=r[0]<=hi] for n,v in tr.items()}
      if kind=="slip":
          sh=rng.normal(0,8,(len(on),2)); bad=dict(zip(sorted(on)[::2],sh)); tr={n:[[r[0],r[1]+bad[n][0],r[2]+bad[n][1]] if n in bad and lo<=r[0]<=hi else r for r in v] for n,v in tr.items()}
      s,cid,lid,gid=B.make_session(shot); s.project.point_finetune=0
      for n,v in tr.items():
          if len(v)>3: B.add_point(s,gid,cid,n,[r[0] for r in v],[r[1:] for r in v])
      opt=B.options(shot); r=solve(s.project,opt); s.batch("x",r.commands()); r=solve(s.project,replace(opt,refine=True,robust_loss="cauchy",robust_scale_px=_scale(s.project,cid))); s.batch("x",r.commands())
      t=time.time(); c=check(s.project,opt); t=time.time()-t
      sc=B.score(shot,B.collect(s,cid,lid,r.report,0))[2]; e=np.array(sc["camera"]["per_frame_position_cm"])
      cc=c.cameras[cid]; inside=(cc.frames>=lo)&(cc.frames<=hi)
      if len(e)!=len(cc.frames): print("frames",len(e),len(cc.frames)); continue
      print(f"{shot[:16]:16s} {kind:7s} noise {c.noise_px:.3f} true err in/out {np.median(e[inside]):.2f}/{np.median(e[~inside]):.2f} cm  likely in/out {np.median(cc.position[inside]):.2f}/{np.median(cc.position[~inside]):.2f}  slide in/out {np.median(cc.slide_px[inside]):.2f}/{np.median(cc.slide_px[~inside]):.2f} area {np.median(cc.area[inside]):.2f}/{np.median(cc.area[~inside]):.2f} minarea {cc.area.min():.2f} n {cc.points[inside].min()}/{cc.points.min()} {t:.1f}s weak", [(w.first,w.last,w.why) for w in cc.weak],flush=True)

if __name__=='__main__': main()
