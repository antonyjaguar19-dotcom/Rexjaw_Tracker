"""Remove Poly (3D Orientation button): while it is on, a click on a face of a
points mesh takes that face out (one undo step per face)."""
from __future__ import annotations

from rexjaw.core.geometry import build


class RemovePolyTool:
    label = "Remove Poly: click a face of a points mesh"

    def __init__(self, ctx):
        self.ctx = ctx

    def press(self, view, e, sx, sy) -> bool:
        p = self.ctx.project
        o, d = view.vc.ray(sx, sy)
        from rexjaw.core.geometry import raycast

        best = None
        for m in p.meshes:
            if not m.source.startswith(build.PREFIX) or m.display == "hidden":
                continue
            md = self.ctx.mesh_data(m)
            if not len(md.tris):
                continue
            W = self.ctx.mesh_world(m)
            v = md.vertices @ W[:3, :3].T + W[:3, 3]
            hit = raycast.ray_triangles(o, d, v[md.tris])
            if hit is not None and (best is None or hit.t < best[1].t):
                best = (m, hit)
        if best is None:
            return False
        cmds = build.remove_face_cmds(p, best[0], best[1].tri)
        if cmds:
            self.ctx.session.batch("Remove poly", cmds)
        return True

    def move(self, *a) -> None:
        pass

    def release(self, *a) -> None:
        pass
