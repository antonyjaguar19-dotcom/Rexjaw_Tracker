import sys,json
sys.path[:0]=['../tools/qc','build','bench/probes']
import cv2,numpy as np
from pathlib import Path
import bench_truth
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots"); s="s2_motion_blur"
load=lambda f:bench_truth.load(s,f)
pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8); mo.shutter=.5
gt,sd=bench_truth.plate_truth(s); sd=list(sd.values())
pts=json.loads((R/s/"gt_points.json").read_text()); X=np.array(list(pts.values())); tr0=json.loads((R/s/"gt_tracks.json").read_text())
vis={p:{r[0] for r in v} for p,v in tr0.items()}; ids=list(pts)
G={f:gt.project(f,X) for f in fr}
tr=SureTracker(pic,mo,(51,51))
for f in range(1010,1030):
    E=[]
    for i,p in enumerate(ids):
        if p[0]=="v" or f not in vis[p] or f+1 not in vis[p]: continue
        q=tr._take(f,G[f][i]); g=tr.look(f+1,q,G[f+1][i],mo.stretch(f,1,G[f][i]),reach=5,want=1)
        if g and g[0].q>.95: E.append(g[0].c-G[f+1][i])
    E=np.array(E); a=np.nanmean(G[f+1]-2*G[f]+G[f-1],0); b=np.nanmean(G[f+2]-2*G[f+1]+G[f],0)
    d=np.array(gt.j["frames"][str(f)]["sub"]["+0.250"])[:3,:3]
    m=np.median(E,0); print(f,len(E),"median e",m.round(2),"spread",np.median(np.abs(E-m),0).round(2),"acc diff",(b-a).round(1), "ratio",(m/(b-a)).round(3))
