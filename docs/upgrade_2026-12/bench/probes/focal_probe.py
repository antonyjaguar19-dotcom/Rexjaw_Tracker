import sys,copy
sys.path.insert(0,"build")
import numpy as np
from dataclasses import replace
from rexjaw.core.tde.scene_import import import_scene
from rexjaw.core.solve.api import *
from rexjaw.core.solve.confidence import check
from rexjaw.core.solve.build import build_problem
def main():
    p=import_scene("../Test/testexported.3de.json").project; cam=p.cameras[0]; L=p.find(cam.lens_id); print("3DE lens focal",L.focal_mm,cam.filmback,"focal_mode",getattr(cam,"focal_mode",None),"curves",list(cam.curves))
    b=build_problem(p,SolveOptions(solve_focal=True)); print(b.problem.gnames, b.state.G, b.problem.lenses[0].g_focal, "exact",b.pt_fixed.sum(),"pts",len(b.pt_fixed))
    for f in (30,37,45,55,61.23,70,90):
        q=copy.deepcopy(p); q.find(cam.lens_id).focal_mm=f
        r=solve(q,SolveOptions(solve_focal=False)); print(f,"fixed: avg",round(r.report.average_px,4),end="  ")
        for c in r.commands(): c.do(q)
        r=solve(q,SolveOptions(solve_focal=True,refine=True)); print("then solved:",r.report.focal_mm,round(r.report.average_px,4),end=" ")
        for c in r.commands(): c.do(q)
        k=check(q,SolveOptions(solve_focal=True)); print("noise",round(k.noise_px,3),"likely focal error",{a:round(v,3) for a,v in k.focal.items()},flush=True)
if __name__=="__main__": main()
