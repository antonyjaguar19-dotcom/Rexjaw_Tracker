"""A small end-to-end run (render a synthetic shot, load, track, solve, orient,
lineup, export, render, CLI) through tools/qa_e2e.py, compared with truth.

The full seven-shot run is `python tools/qa_e2e.py` (see docs/QA_REPORT.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@pytest.mark.parametrize("shot", ["handheld_blur"])
def test_quick_e2e(qapp, tmp_path, shot):
    from tools import qa_e2e
    from tools.synth.synth import generate

    folder = generate(shot, tmp_path / "shots", ss=1, workers=4, frames=20, scale=0.5, log=lambda *a: None)
    res = qa_e2e.run_shot(folder, tmp_path / "e2e", n_points=24)
    st = res["steps"]
    failed = {k: v.get("exception", v) for k, v in st.items() if not v.get("ok", True)}
    assert not failed, failed
    assert not res["errors"], res["errors"]
    acc = st["track"]["main"]["accuracy_px"]["error"]
    assert acc["median"] < 0.6, acc
    assert st["solve"]["average_px"] < 0.3, st["solve"]
    cmp_ = st["compare"]["main"]
    assert cmp_["focal_rel_err_pct"]["max"] < 1.0, cmp_
    assert cmp_["rotation_deg"]["max"] < 0.5, cmp_
    assert st["lineup"]["corner_reprojection_px"]["max"] < 2.0, st["lineup"]
    for fmt in ("maya", "nuke", "fbx", "blender"):
        v = st["export"][fmt]["verify"]
        assert v["projection_error_px"] < 0.5, (fmt, v)
    assert not [d for d in res["defects"] if d["severity"] in ("blocker", "major")], res["defects"]
