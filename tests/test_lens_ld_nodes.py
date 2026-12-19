"""Our lens models against the real LD_3DE4 nodes (Science-D-Visions' Nuke plugin).

tests/data/ld_nodes.json holds what the nodes answered in Nuke 15.0: every
parameter on its own and random mixes of all of them, both directions, with
square pixels and with pixel aspect 2 plus a lens centre offset. The nodes work
in 32 bit, so a few 1e-5 px is as close as it gets.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rexjaw.core.lens import LensContext, backend, get_model

DATA = json.loads((Path(__file__).parent / "data" / "ld_nodes.json").read_text(encoding="utf-8"))
W, H = DATA["width"], DATA["height"]
CONTEXT = {
    "plain": LensContext(W, H, (36.0, 20.25), 1.0, 24.0),
    "anamorphic+offset": LensContext(W, H, (21.95, 24.0), 2.0, 50.0, center_offset_mm=(0.6, -0.35)),
}
MODELS = sorted({c["model"] for c in DATA["cases"]})


@pytest.mark.parametrize("impl", ["cpp", "numpy"])
@pytest.mark.parametrize("name", MODELS)
def test_matches_the_real_node(name, impl, monkeypatch):
    if impl == "cpp" and backend.cpp_module() is None:
        pytest.skip("the maths core is not built")
    monkeypatch.setattr(backend, "active", lambda: impl)
    m, P = get_model(name), np.array(DATA["points"])
    checked = 0
    for c in DATA["cases"]:
        if c["model"] != name:
            continue
        ctx, p = CONTEXT[c["context"]], {**m.defaults(), **c["params"]}
        theirs = np.array(c["source"])
        plate, flat = (theirs, P) if c["direction"] == "undistort" else (P, theirs)
        # only where the lens is one to one, all the way from the middle of the
        # image: past its fold a node gives some point or other
        with np.errstate(invalid="ignore"):                   # (where there is no answer the node is off)
            good = np.linalg.norm(m.undistort(plate, p, ctx) - flat, axis=1) < 5 if c["direction"] == "undistort" else True
        good &= (np.abs(plate - (W / 2, H / 2)) < 2 * W).all(1)
        for s in np.linspace(0, 1, 21):
            q, e = (W / 2, H / 2) + s * (plate - (W / 2, H / 2)), 0.01
            a, b, d = (m.undistort(q + o, p, ctx) for o in ((0, 0), (e, 0), (0, e)))
            det = ((b - a)[:, 0] * (d - a)[:, 1] - (b - a)[:, 1] * (d - a)[:, 0]) / e ** 2
            good &= np.isfinite(det) & (det > 0.05)
        ours = (m.distort if c["direction"] == "undistort" else m.undistort)(P, p, ctx)
        err = np.abs(ours - theirs)[good]
        assert np.isfinite(err).all() and len(err) > 0.4 * len(P), (c["context"], c["set"], len(err))
        assert err.max() < 2e-4, (c["context"], c["set"], c["direction"], err.max())
        checked += 1
    assert checked > 20


def test_rescale_alone_changes_nothing():
    m, P = get_model("anamorphic_rescaled_deg4"), np.array(DATA["points"])
    assert np.allclose(m.undistort(P, {**m.defaults(), "Rescale": 1.3}, CONTEXT["anamorphic+offset"]), P)
