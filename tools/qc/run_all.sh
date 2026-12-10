#!/bin/bash
# Run every rendered QC shot through both tools on the ground-truth tracks.
#   bash tools/qc/run_all.sh [shot ...]
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
ROOT=E:/QC_3DE_vs_RexJaw/shots
SHOTS=${@:-s2_motion_blur s3_rolling_shutter s4_anim_distortion s5_anim_focal s6_anim_focal_distortion}
for s in $SHOTS; do
  d=$ROOT/$s
  while [ "$(ls $d/undist 2>/dev/null | wc -l)" -lt 72 ] || [ ! -f $d/gt.json ]; do sleep 20; done
  sleep 15
  [ -f $d/plates/1072.png ] || $PY tools/qc/make_plates.py $d 2>&1 | grep -v libpng
  [ -f $d/gt_tracks.json ] || $PY tools/qc/make_gt_tracks.py $d
  $PY tools/qc/run_rexjaw.py $d --tracks $d/gt_tracks.json --tag rexjaw_gt 2>&1 | grep "\[RexJaw" | tail -3
  $PY tools/qc/run_3de.py $d --tracks $d/gt_tracks.json --tag 3de_gt 2>&1 | grep -v "^\[3DE.*\.\.\.$" | tail -4
done
$PY tools/qc/compare.py $ROOT --tags rexjaw_gt 3de_gt > /dev/null
echo ALL DONE
