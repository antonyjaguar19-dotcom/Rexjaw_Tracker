import sys,json
sys.path[:0]=['../tools/qc','build']
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from gtlib import GT
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots")
s=sys.argv[1]; sh=float(sys.argv[2])
load=lambda f:cv2.cvtColor(cv2.imread(str(R/s/"plates"/f"{f:04d}.png")),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8); mo.shutter=sh
import bench_truth; gt,_sd=bench_truth.plate_truth(s); sd=list(_sd.values()); tr=SureTracker(pic,mo)
X=np.array([q["world"] for q in sd]); G={f:gt.project(f,X) for f in fr}
# GT position as start, one step with the seed pattern: direct error by distance in frames
for dist in (1,2,4,8,16,24):
    E=[];Q=[];V=[]
    for i,q in enumerate(sd):
        f0=q["frame"]; f=f0+dist if f0+dist<=1072 else f0-dist
        if not np.isfinite(G[f][i]).all() or not tr.inside(G[f][i]): continue
        p=tr._take(f0,(q["x"],q["y"]))
        g=tr.look(f,p,G[f][i],np.eye(2),reach=6,want=1)
        if g and g[0].q>.8: E.append(g[0].c-G[f][i]);Q.append(g[0].q);V.append(mo.speed(f,G[f][i])-0*mo.speed(f0,(q["x"],q["y"])))
    E=np.array(E);V=np.array(V);u=V/np.linalg.norm(V,axis=1)[:,None]
    along=(E*u).sum(1);ac=E[:,0]*-u[:,1]+E[:,1]*u[:,0]
    print(dist,len(E),"q %.3f"%np.median(Q),"|e| med %.3f"%np.median(np.hypot(*E.T)),"along med %.3f mad %.3f"%(np.median(along),np.median(abs(along))),"across med %.3f mad %.3f"%(np.median(ac),np.median(abs(ac))),"mean e",E.mean(0).round(2))
