import sys,json
sys.path[:0]=['../tools/qc','build','bench/probes']
import cv2,numpy as np
from pathlib import Path
import bench_truth
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots"); s="s2_motion_blur"
load=lambda f:cv2.cvtColor(cv2.imread(str(R/s/"plates"/f"{f:04d}.png")),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8)
gt,sd=bench_truth.plate_truth(s); sd=list(sd.values())
X=np.array([q["world"] for q in sd]);G={f:gt.project(f,X) for f in fr}
flow_blur=mo.blur
def true_blur(i0):
    def b(f,xy):
        sh=mo.shutter; j=cur[0]
        a,c,d=G[max(f-1,1001)][j],G[f][j],G[min(f+1,1072)][j]
        return np.stack([sh*(d-a)/2, sh*sh*.5*(a+d-2*c)])
    return b
cur=[0]
eps=2.0
def jac(i,f0,f):
    # true affine of the patch from the truth: skip, identity
    return np.eye(2)
for kind in ("flow","true"):
  for sh in (.5,):
    for pat in (31,51):
      for model in ("translation","similarity","affine"):
        mo.shutter=sh; mo.blur=flow_blur if kind=="flow" else true_blur(0)
        tr=SureTracker(pic,mo,(pat,pat)); E=[]
        for dist in (1,2,4):
            for i,q in enumerate(sd):
                cur[0]=i; f0=q["frame"]; f=f0+dist
                if f>1071 or f0<1002 or not tr.inside(G[f][i]): continue
                A=np.eye(2)
                for k in range(f0,f): A=mo.stretch(k,1,G[k][i])@A
                p=tr._take(f0,(q["x"],q["y"])); g=tr.look(f,p,G[f][i],A,reach=5,want=1,model=model)
                if g and g[0].q>.9: E.append(g[0].c-G[f][i])
        E=np.array(E); print(kind,sh,pat,model,len(E),"|e| med %.3f p90 %.3f"%tuple(np.percentile(np.hypot(*E.T),[50,90])))
