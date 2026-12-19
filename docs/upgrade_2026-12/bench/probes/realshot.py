"""Real footage, artist's 3DE solve vs RexJaw from scratch, same 2D tracks."""
import sys,copy,time,json; sys.path.insert(0,"E:/CHAT_GPT/RexJaw_Tracker")
import numpy as np
from scipy.optimize import least_squares
from rexjaw.core.tde.scene_import import import_scene
from rexjaw.core.tde import compare as C
from rexjaw.core.solve.api import solve, SolveOptions
from rexjaw.core.lens import get_model, LensContext
F="E:/CHAT_GPT/RexJaw_Tracker/Test/testexported.3de.json"; r=import_scene(F); p=r.project
print("problems",[x[:140] for x in r.problems][:8]); cam=p.cameras[0]; lens=p.find(cam.lens_id)
d=r.data; L=d["lenses"][0]; W,H=cam.width,cam.height; s=L["samples"][0]
P=np.array(s["plate_unit"])*[W,-H]+[0,H]; T=np.array(s["ideal_unit"])*[W,-H]+[0,H]
m=get_model(lens.model); ctx=LensContext(W,H,tuple(cam.filmback),cam.pixel_aspect,lens.focal_mm); n=[q.name for q in m.params][:11]
v=least_squares(lambda v:(m.undistort(P,{**m.defaults(),**dict(zip(n,v))},ctx)-T).ravel(),np.zeros(11),x_scale=[.1]*10+[1]).x
fit=dict(zip(n,map(float,v)))
print("size",W,H,"frames",cam.first_frame,cam.last_frame,"focal",lens.focal_mm,"fb",cam.filmback,lens.model)
for g in p.groups: print(g.name,g.kind,len(g.points),"solved",sum(q.solved for q in g.points),"survey",{str(q.survey) for q in g.points},"passive",sum(q.passive for q in g.points),"weights",{q.weight for q in g.points}, "tracks frames",[len(next(iter(q.tracks.values())).frames) for q in g.points if q.tracks][:40])
lens.distortion={**lens.distortion,**fit}
ref=C.reference(p); ref_d=ref if isinstance(ref,dict) else {}
print("ref keys",list(ref_d)[:20])
d0=C.deviation(p); print("3DE solve measured by RexJaw (lens restored): mean %.4f median %.4f max %.4f n %s"%(d0["mean"],d0.get("median",np.nan),d0["max"],d0.get("n")))
print({k:(v if not isinstance(v,dict) else "...") for k,v in d0.items()})
ids=[g.id for g in p.groups if g.kind=="camera"]
p.extra["tde_reference"]=C.reference_from_project(p) if False else ref
from rexjaw.core.geometry import xform
print("3DE focal curve", [round(float(xform.focal_mm(cam,lens,f)),4) for f in (25,60,100)])
q=copy.deepcopy(p); res=solve(q,SolveOptions(groups=ids,mode="free",solve_focal=True))
for c in res.commands(): c.do(q)
g=q.find(ids[0]); g0=p.find(ids[0])
print("unsolved after RexJaw:",[(x.name,str(x.survey),x.solved) for x in g.points if not x.solved][:20]); print("exact:",sum(str(x.survey)=="exact" for x in g.points))
for tag,pr in (("3DE",p),("RexJaw",q)):
    pr2=copy.deepcopy(pr); sv={x.id:x.survey_pos for x in pr2.find(ids[0]).points if str(x.survey)=="exact"}
    for x in pr2.find(ids[0]).points:
        if x.id in sv and sv[x.id] is not None: 
            if tag=="3DE": print("  exact",x.name,"3DE calc vs survey cm",round(float(np.linalg.norm(np.array(x.pos)-sv[x.id])),4)) if x.name in("02","03") else None
            x.pos=list(sv[x.id]); x.solved=True
    e=C.deviation(pr2); pts=e["points"]; fr=[k for k in pts if k not in sv]; 
    print(tag,"all points: n",e["n"],"mean %.4f median %.4f max %.4f rms %.4f"%(e["mean"],e["median"],e["max"],e["rms"]),"| mean of point avgs %.4f"%np.mean(list(pts.values())),"| free %.4f exact %.4f"%(np.mean([pts[k] for k in fr]),np.mean([pts[k] for k in sv if k in pts])))
print("MSG",res.report.messages[:30]); print("EXTRA",{k:str(v)[:200] for k,v in res.report.extra.items()})
from dataclasses import fields
a=next(x for x in g0.points if x.name=="02"); b=next(x for x in g0.points if x.name not in("02","03","04","10","11","24","25","27","28","29","32","34","36","37") and str(x.survey)=="free")
for x in (a,b):
    print({f.name:(v if not hasattr(v,"__len__") or len(v)<8 else "..") for f in fields(x) for v in [getattr(x,f.name)] if f.name not in("tracks","curves")})
raw={y["name"]:(y["calc_mode"],y["survey"],y["weight"]) for y in d["groups"][0]["points"]}; print(raw)
from rexjaw.core.solve import transforms as TT
C0=np.array([TT.camera_to_world(cam,f)[:3,3] for f in range(25,101)])
print("PAR camera travel cm",round(float(np.linalg.norm(C0[-1]-C0[0])),1), "extent",np.ptp(C0,0).round(1))
for x in g0.points:
    fr=[f for f,o in zip(x.tracks[cam.id].frames,x.tracks[cam.id].valid) if o]; v=np.array([np.array(x.pos)-C0[int(f)-25] for f in fr]); dist=np.linalg.norm(v,axis=1).mean(); v/=np.linalg.norm(v,axis=1)[:,None]
    ang=np.degrees(np.arccos(np.clip(v@v.T,-1,1))).max(); print("PAR",x.name,str(x.survey),"solved by RexJaw",g.points[[y.name for y in g.points].index(x.name)].solved,"max parallax deg %.3f dist %.0f"%(ang,dist))
import json as _j
out={}
for a,b in zip(g0.points,g.points):
    Xa,Xb=np.array(a.pos),np.array(b.pos)
    out[a.name]=(Xa,Xb)
bad=[n for n in out if res.report.weak_points.get(next(x.id for x in g.points if x.name==n))]
for n in bad: print("WEAK",n,"deg %.3f"%res.report.weak_points[next(x.id for x in g.points if x.name==n)],"3DE depth %.0f RexJaw depth %.0f"%(np.linalg.norm(out[n][0]-C0.mean(0)),np.linalg.norm(out[n][1]-C0.mean(0))))
C1=np.array([TT.camera_to_world(q.cameras[0],f)[:3,3] for f in range(25,101)]); print("camera rms vs 3DE cm",np.sqrt(((C1-C0)**2).sum(1).mean()).round(3), "WARN",res.report.warnings)
