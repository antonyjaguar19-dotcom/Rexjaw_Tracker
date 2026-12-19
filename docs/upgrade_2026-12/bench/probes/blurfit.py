import sys,json
sys.path[:0]=['../tools/qc','build','bench/probes']
import cv2,numpy as np
from pathlib import Path
import bench_truth
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots"); s="s2_motion_blur"
load=lambda f:cv2.cvtColor(cv2.imread(str(R/s/"plates"/f"{f:04d}.png")),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8); mo.shutter=.5
gt,sd=bench_truth.plate_truth(s); sd=list(sd.values()); tr=SureTracker(pic,mo)
import bench; bend0=mo.blur
for mode in ("bend","straight"):
    if mode=="straight": mo.blur=lambda f,xy: bend0(f,xy)*np.array([[1.],[0.]])
    E=[];V=[];A=[]
    X=np.array([q["world"] for q in sd]);G={f:gt.project(f,X) for f in fr}
    for dist in (1,2,4,8):
      for i,q in enumerate(sd):
        f0=q["frame"]; f=f0+dist
        if f>1071 or f0<1002 or not tr.inside(G[f][i]): continue
        p=tr._take(f0,(q["x"],q["y"])); g=tr.look(f,p,G[f][i],np.eye(2),reach=6,want=1)
        if g and g[0].q>.95:
            vel=lambda k:(G[k+1][i]-G[k-1][i])/2; acc=lambda k:G[k+1][i]-2*G[k][i]+G[k-1][i]
            E.append(g[0].c-G[f][i]);V.append(vel(f)-vel(f0));A.append(acc(f)-acc(f0))
    E,V,A=map(np.array,(E,V,A)); ok=np.isfinite(E+V+A).all(1)&(np.abs(E).max(1)<5); E,V,A=E[ok],V[ok],A[ok]
    M=np.stack([V.ravel(),A.ravel()],1); sol,*_=np.linalg.lstsq(M,E.ravel(),rcond=None); r=E.ravel()-M@sol
    for _ in range(5):
        w=np.abs(r)<3*np.median(np.abs(r)); sol,*_=np.linalg.lstsq(M[w],E.ravel()[w],rcond=None); r=E.ravel()-M@sol
    print(mode,len(E),"time offset (frames) %.4f  accel coeff %.4f"%tuple(sol),"|e| before %.3f after %.3f"%(np.median(np.abs(E)),np.median(np.abs(r))))
