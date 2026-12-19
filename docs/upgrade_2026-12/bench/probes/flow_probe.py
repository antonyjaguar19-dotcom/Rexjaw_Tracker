import sys,json,time
sys.path[:0]=['../tools/qc']
import cv2,numpy as np
from pathlib import Path
from gtlib import GT
R=Path("E:/QC_3DE_vs_RexJaw/shots")
def gray(s,f): return cv2.cvtColor(cv2.imread(str(R/s/"plates"/f"{f:04d}.png")),cv2.COLOR_BGR2GRAY)
def dis(a,b,init=None,preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
    d=cv2.DISOpticalFlow_create(preset); 
    if init is not None: d.setUseSpatialPropagation(True)
    return d.calc(a,b,init)
def phase(a,b,k=4):
    A=cv2.resize(a,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA).astype(np.float32);B=cv2.resize(b,None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA).astype(np.float32)
    w=cv2.createHanningWindow(A.shape[::-1],cv2.CV_32F)
    (dx,dy),r=cv2.phaseCorrelate(A,B,w); return dx*k,dy*k,r
for s in ["s1_easy","s2_motion_blur","s3_rolling_shutter","s5_anim_focal"]:
    gt=GT(R/s); X=np.array(list(json.loads((R/s/"gt_points.json").read_text()).values()))
    tr=json.loads((R/s/"gt_tracks.json").read_text()); ids=list(json.loads((R/s/"gt_points.json").read_text()))
    pos={p:{r[0]:r[1:] for r in tr[p]} for p in ids}
    E1,E2,E3=[],[],[];t=0
    for f in range(1001,1071,6):
        a,b=gray(s,f),gray(s,f+1)
        P=[(pos[p][f],pos[p][f+1]) for p in ids if f in pos[p] and f+1 in pos[p]]
        if not P: continue
        x0=np.array([q[0] for q in P]);x1=np.array([q[1] for q in P])
        t0=time.time();F=dis(a,b);t+=time.time()-t0
        def at(F,x): return cv2.remap(F,(x[:,0]-.5).astype(np.float32),(x[:,1]-.5).astype(np.float32),cv2.INTER_LINEAR).reshape(-1,2)
        E1+=list(np.linalg.norm(at(F,x0)+x0-x1,axis=1))
        dx,dy,r=phase(a,b); init=np.zeros((*a.shape,2),np.float32);init[...,0]=dx;init[...,1]=dy
        E3+=list(np.linalg.norm([dx,dy]+x0-x1,axis=1))
        # shift image b by global motion, then flow on the remainder
        M=np.float32([[1,0,dx],[0,1,dy]]); bb=cv2.warpAffine(b,M,(1920,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        F2=dis(a,bb); E2+=list(np.linalg.norm(at(F2,x0)+[dx,dy]+x0-x1,axis=1))
    q=lambda e:np.percentile(e,[50,80,95]).round(2)
    print(s,"DIS",q(E1),"| shift+DIS",q(E2),"| shift only",q(E3),"| s/flow",round(t/12,3))
