#!/usr/bin/env bash
# Full pipeline. Every stage is resumable; re-run the script after a crash.
#   scripts/run_all.sh data/raw/segment-XXXX_with_camera_labels.tfrecord myscene [extra --set overrides]
set -euo pipefail
cd "$(dirname "$0")/.."
TF=${1:?tfrecord}; NAME=${2:?scene name}; shift 2
SET=("$@")
eval "$(conda shell.bash hook)"
S=data/$NAME; R=runs/$NAME; O=renders/$NAME
time_stage() { echo; echo "=== $1 ($(date +%H:%M:%S)) ==="; }

time_stage "1/6 extract";  [ -f "$S/meta.json" ] || conda run --no-capture-output -n chasecam-waymo python -m chasecam.extract --tfrecord "$TF" --out "$S" ${SET:+--set "${SET[@]}"}
time_stage "2/6 train";    conda run --no-capture-output -n chasecam python -m chasecam.train --scene "$S" --out "$R" ${SET:+--set "${SET[@]}"}
time_stage "3/6 render";   [ -f "$O/raw/frames.json" ] || conda run --no-capture-output -n chasecam python -m chasecam.render --scene "$S" --run "$R" --out "$O/raw" ${SET:+--set "${SET[@]}"}
time_stage "4/6 difix";    conda run --no-capture-output -n chasecam-difix python -m chasecam.refine_difix --renders "$O/raw" --out "$O/difix" ${SET:+--set "${SET[@]}"}
time_stage "5/6 seedvr2";  [ -f "$O/seedvr2/frames.json" ] || conda run --no-capture-output -n chasecam python -m chasecam.enhance_seedvr2 --frames "$O/difix" --out "$O/seedvr2" ${SET:+--set "${SET[@]}"}
time_stage "6/6 video"
conda run --no-capture-output -n chasecam python -m chasecam.make_video --frames "$O/seedvr2" --out "$O/chasecam.mp4"
conda run --no-capture-output -n chasecam python -m chasecam.make_video --frames "$O/seedvr2" --with_reference --out "$O/compare.mp4"
conda run --no-capture-output -n chasecam python -m chasecam.make_video --frames "$O/raw" "$O/difix" "$O/seedvr2" --labels "raw splat" "+ Difix" "+ SeedVR2" --height 576 --out "$O/stages.mp4"
echo; echo "Videos in $O/  (chasecam.mp4, compare.mp4, stages.mp4). Splat: $R/scene.ply"
