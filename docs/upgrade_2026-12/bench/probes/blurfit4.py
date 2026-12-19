import sys,json
sys.path[:0]=['../tools/qc','build','bench/probes']
import cv2,numpy as np
from pathlib import Path
import bench_truth
import rexjaw.core.track.sure as SU
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots")
for s,sh in (("s2_motion_blur",.55),("s1_easy",0)):
  load=lambda f:bench_truth.load(s,f)
  pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8); mo.shutter=sh
  gt,sd=bench_truth.plate_truth(s); sd=list(sd.values())
  X=np.array([q["world"] for q in sd]);G={f:gt.project(f,X) for f in fr}
  for grow,win in ((0,9),(0,.35),(.6,.35),(1,9),(1,.35),(1,.25),(1.5,.35),(1.5,.25)):
    SU.GROW=grow;SU.WINDOW=win; tr=SureTracker(pic,mo); out=[]
    for dists in ((1,2,4),(10,16)):
      E=[]; n=0
      for dist in dists:
        for i,q in enumerate(sd):
            f0=q["frame"]; f=f0+dist
            if f>1071 or f0<1002 or not tr.inside(G[f][i]): continue
            A=np.eye(2); n+=1
            for k in range(f0,f): A=mo.stretch(k,1,G[k][i])@A
            p=tr._take(f0,(q["x"],q["y"])); g=tr.look(f,p,G[f][i]+[3,-3],A,reach=10,want=1)
            if g and g[0].q>.6: E.append(g[0].c-G[f][i])
      E=np.hypot(*np.array(E).T); out.append("n %d/%d med %.3f p75 %.3f p90 %.2f >2px %d"%(len(E),n,*np.percentile(E,[50,75,90]),(E>2).sum()))
    print(s,grow,win," | ".join(out),flush=True)
