import sys,json,time
sys.path[:0]=['../tools/qc','build']
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from gtlib import GT
sys.path.insert(0,'bench/probes')
import bench_truth
from rexjaw.core.track.sure import *
from rexjaw.core.track.motion import PictureMotion
R=Path("E:/QC_3DE_vs_RexJaw/shots")
check="--nocheck" not in sys.argv
for s in [a for a in sys.argv[1:] if not a.startswith("-")] or ["s1_easy","s2_motion_blur","s3_rolling_shutter"]:
    load=lambda f:bench_truth.load(s,f)
    pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); t0=time.time()
    with ThreadPoolExecutor(8) as ex: list(ex.map(pic.get,fr))
    mo.measure(fr,pic.small8); t1=time.time()
    sh=find_shutter(pic,mo,fr); t2=time.time()
    import bench_truth; gt,_sd=bench_truth.plate_truth(s); sd=list(_sd.values()); tr=SureTracker(pic,mo)
    with ThreadPoolExecutor(12) as ex: res=list(ex.map(lambda q:tr.track(q["frame"],(q["x"],q["y"]),1001,1072,check),sd))
    t3=time.time(); X=np.array([q["world"] for q in sd]); G={f:gt.project(f,X) for f in fr}
    off=0;E=[];n=0;vis=0;badf=0;lens=[]
    for i,(q,r) in enumerate(zip(sd,res)):
        e=np.array([np.hypot(*(np.array(p)-G[f][i])) for f,p in zip(r.frames,r.xy)]); e=e[np.isfinite(e)]
        n+=len(e);E+=list(e);badf+=int((e>2).sum());lens.append(len(e))
        if np.median(e)>=2: off+=1
    vis=sum(int(((g[:,0]>16)&(g[:,0]<1904)&(g[:,1]>16)&(g[:,1]<1064)).sum()) for g in G.values())
    print(f"{s:22s} shutter {sh:.2f} off {off} frames {n}/{vis} bad frames {badf} med {np.median(E):.3f} p80 {np.percentile(E,80):.2f} p95 {np.percentile(E,95):.2f} len {np.median(lens):.0f} | flow {t1-t0:.1f}s shutter {t2-t1:.1f}s track {t3-t2:.1f}s",flush=True)
    import collections
    print("   ",collections.Counter(w.split(' at')[0] for r in res for w in r.stopped.split("; ")))
