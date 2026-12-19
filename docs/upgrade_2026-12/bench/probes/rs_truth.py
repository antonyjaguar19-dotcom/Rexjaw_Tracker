import sys,json
sys.path[:0]=['../tools/qc','build']
import cv2,numpy as np
from pathlib import Path
from gtlib import GT
from rexjaw.core.track.sure import *
R=Path("E:/QC_3DE_vs_RexJaw/shots"); s="s3_rolling_shutter"
load=lambda f:cv2.cvtColor(cv2.imread(str(R/s/"plates"/f"{f:04d}.png")),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
pic=Pictures(load); mo=PictureMotion(1920,1080); fr=list(range(1001,1073)); mo.measure(fr,pic.small8)
sd=json.loads((R/s/"seeds.json").read_text()); tr=SureTracker(pic,mo)
T=[tr.follow(q["frame"],(q["x"],q["y"]),min(1072,q["frame"]+20)) for q in sd[:72]]
for rs in (0.30,0.33,0.36,0.39,0.42,0.45):
    gt=GT(R/s); gt.rs=rs; E=[]
    for q,t in zip(sd,T):
        o,d=gt.ray(q["frame"],q["x"],q["y"]); X=gt.raycast(o,d)
        if X is None: continue
        for f,p in list(zip(t.frames,t.xy))[1:]:
            g=gt.project(f,X)[0]; E.append(np.hypot(*(p-g)))
    print(rs,"med %.3f p80 %.3f"%tuple(np.nanpercentile(E,[50,80])),len(E))
