#!/usr/bin/env bash
# Print location / time / weather / moving-object counts for a segment before you commit 2h of training.
set -euo pipefail
eval "$(conda shell.bash hook)"
conda run --no-capture-output -n chasecam-waymo python - "$1" <<'PY'
import sys, numpy as np, tensorflow as tf
from waymo_open_dataset import dataset_pb2
tracks = {}
for i, d in enumerate(tf.data.TFRecordDataset(sys.argv[1])):
    f = dataset_pb2.Frame(); f.ParseFromString(bytearray(d.numpy()))
    if i == 0:
        s = f.context.stats; print(f"{f.context.name}\n  location={s.location} time={s.time_of_day} weather={s.weather}")
    for l in f.laser_labels:
        tracks.setdefault((l.type, l.id), []).append(np.hypot(l.metadata.speed_x, l.metadata.speed_y))
moving = [k for k, v in tracks.items() if max(v) > 1.0]
print(f"  frames={i+1}  tracks={len(tracks)}  moving vehicles={sum(k[0]==1 for k in moving)}  moving peds={sum(k[0]==2 for k in moving)}")
PY
