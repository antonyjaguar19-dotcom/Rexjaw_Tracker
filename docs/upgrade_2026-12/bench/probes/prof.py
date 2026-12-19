import sys,time,cProfile,pstats
sys.path[:0]=['build','bench/probes']
import numpy as np,bench_truth
from rexjaw.core.track.sure import *
fr=list(range(1001,1073)); s="s2_motion_blur"
pic=Pictures(lambda f:bench_truth.load(s,f)); mo=PictureMotion(1920,1080); mo.measure(fr,pic.small8); mo.shutter=.57
tr=SureTracker(pic,mo); sd=list(bench_truth.plate_truth(s)[1].values())[:6]
for q in sd[:1]: tr.track(q["frame"],(q["x"],q["y"]),1001,1072)
pr=cProfile.Profile(); t=time.time(); pr.enable(); n=0
for q in sd: n+=len(tr.track(q["frame"],(q["x"],q["y"]),1001,1072).frames)
pr.disable(); print(n,"frames",round(time.time()-t,2),"s"); pstats.Stats(pr).sort_stats("tottime").print_stats(14)
