"""The artist's own shot, tracked and solved from the plate, next to their 3DE tracks and camera.
Reads the plate, writes nothing beside it."""
import sys,copy,time
sys.path.insert(0,"build")
import numpy as np, cv2
def main():
    from rexjaw.core.geometry import xform
    from rexjaw.core.tde.scene_import import import_scene
    from rexjaw.core.track import data as D
    from rexjaw.core.track.engine import ArraySource
    from rexjaw.core.solve.api import SolveOptions, evaluate_error
    from rexjaw.core.solve.whole_shot import whole_shot
    from rexjaw.core.solve import transforms as T
    p=import_scene("../Test/testexported.3de.json").project; cam=p.cameras[0]; F=range(cam.first_frame,cam.last_frame+1)
    lut=np.array([(v/255/12.92 if v/255<=.04045 else ((v/255+.055)/1.055)**2.4) for v in range(256)],np.float32)
    class Src(ArraySource):
        def get(self,f):
            from rexjaw.core.track.image import FrameView
            g=cv2.imread(cam.footage.replace("####",f"{f:04d}").replace("\\","/"))
            return None if g is None else FrameView(np.dstack([lut[g[...,::-1]],np.ones(g.shape[:2],np.float32)]),None)
        def size(self): return cam.width,cam.height
    src=Src({}); src.frames=src
    C0=np.array([T.camera_to_world(cam,f)[:3,3] for f in F]); R0=np.array([T.camera_to_world(cam,f)[:3,:3] for f in F])
    keys={q.name:int((D.track_of(q,cam.id).valid&D.track_of(q,cam.id).keyed).sum()) for q in p.points()}; print("size",cam.width,cam.height,"keyframes per point",sorted(keys.values()))
    from scipy.optimize import least_squares
    from rexjaw.core.tde.scene_import import import_scene as I
    from rexjaw.core.lens import get_model, LensContext
    lens=p.find(cam.lens_id); sm=I("../Test/testexported.3de.json").data["lenses"][0]["samples"][0]; W,H=cam.width,cam.height
    P=np.array(sm["plate_unit"])*[W,-H]+[0,H]; TT=np.array(sm["ideal_unit"])*[W,-H]+[0,H]; m=get_model(lens.model); ctx=LensContext(W,H,tuple(cam.filmback),cam.pixel_aspect,lens.focal_mm); n=[z.name for z in m.params][:11]
    v=least_squares(lambda v:(m.undistort(P,{**m.defaults(),**dict(zip(n,v))},ctx)-TT).ravel(),np.zeros(11),x_scale=[.1]*10+[1]).x; lens.distortion={**lens.distortion,**dict(zip(n,map(float,v)))}
    for tag,new,foc in (("your keyframes, your lens",False,False),("your keyframes, focal solved",False,True),("bare plate, your lens",True,False),("bare plate, focal solved",True,True)):
        q=copy.deepcopy(p); t=time.time()
        if new:
            for g in q.groups: g.points.clear()
            q=copy.deepcopy(q)
        r=whole_shot(q,cam.id,src,SolveOptions(solve_focal=foc),cam.first_frame,cam.last_frame,points=60 if new else 0)
        for c in r.commands(): c.do(q)
        c2=q.find(cam.id); A=np.array([T.camera_to_world(c2,f)[:3,3] for f in F]); a,g=A-A.mean(0),C0-C0.mean(0); U,S,V=np.linalg.svd(g.T@a); d=np.diag([1,1,np.linalg.det(U@V)]); R=U@d@V; k=(S*np.diag(d)).sum()/(a*a).sum(); e=np.linalg.norm(k*(R@a.T).T-g,axis=1)
        if not new:
            off=[]
            for x in p.points():
                t0,t1=D.track_of(x,cam.id),D.track_of(q.find(x.id),cam.id); m1={int(f):v for f,v,o in zip(t1.frames,t1.xy,t1.valid) if o}
                z=[np.hypot(*(v-m1[int(f)])) for f,v,o in zip(t0.frames,t0.xy,t0.valid) if o and int(f) in m1]
                if z: off.append((round(float(np.median(z)),2),x.name,len(z),int(t0.valid.sum())))
            print("   distance to the 3DE tracks, px per point:",sorted(off)[::-1][:8],"median of points",np.median([o[0] for o in off]),"frames kept",sum(o[2] for o in off),"of",sum(o[3] for o in off))
        print(f"{tag}: avg {r.report.average_px:.3f} px, camera path vs 3DE {np.median(e):.2f} cm (travel {np.linalg.norm(C0[-1]-C0[0]):.0f} cm), focal {xform.focal_mm(c2,q.find(c2.lens_id),60.0):.2f} vs {xform.focal_mm(cam,p.find(cam.lens_id),60.0):.2f}, {time.time()-t:.0f}s"); print("   "+"\n   ".join(r.report.messages+["WARN "+w for w in r.report.warnings]),flush=True)
if __name__=="__main__": main()
