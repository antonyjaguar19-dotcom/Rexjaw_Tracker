import sys,time
sys.argv,ARGV=[sys.argv[0]],sys.argv
sys.path[:0]=['bench']
import bench as B, numpy as np
from rexjaw.core.track.engine import ArraySource
from rexjaw.core.solve.whole_shot import whole_shot
def main():
  for shot in ARGV[1:]:
    s,cid,lid,gid=B.make_session(shot); src=ArraySource(B.plate_frames(shot)); t=time.time(); last=[""]
    def say(a,x):
        if x.split(":")[0]!=last[0]: last[0]=x.split(":")[0]; pass
    r=whole_shot(s.project,cid,src,B.options(shot),B.FIRST,B.LAST,progress=say); s.batch("x",r.commands())
    n=len(list(s.project.points())); gt,_=B.plate_truth(shot); cam=s.project.find(cid)
    from rexjaw.core.solve.transforms import camera_to_world
    fr=range(B.FIRST,B.LAST+1); A=np.array([camera_to_world(cam,f)[:3,3] for f in fr]); G=np.array([100*gt.matrix(f)[:3,3] for f in fr])
    a,g=A-A.mean(0),G-G.mean(0); U,S,V=np.linalg.svd(g.T@a); D=np.diag([1,1,np.linalg.det(U@V)]); k=(S*np.diag(D)).sum()/(a*a).sum(); e=np.linalg.norm(k*(U@D@V@a.T).T-g,axis=1)
    fe=np.abs([cam.value("focal",f,s.project.find(lid).focal_mm)-gt.lens(f)["focal"] for f in fr])
    print(f"{shot} points {n} path error cm median {np.median(e):.3f} max {e.max():.2f} focal err mm {np.median(fe):.4f} avg {r.report.average_px:.3f} {time.time()-t:.0f}s"); print("   "+"\n   ".join(r.report.messages),flush=True)
if __name__=="__main__": main()
