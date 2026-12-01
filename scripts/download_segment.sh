#!/usr/bin/env bash
# Download ONE Waymo Open Dataset Perception segment (~1 GB, 20 s, 5 cameras + 5 LiDARs).
#
# Before this works you must:
#   1. Register + accept the Waymo Open Dataset license (non-commercial) at https://waymo.com/open/
#   2. Install the Google Cloud CLI and run:  gcloud auth login
#
# Browse the bucket to pick a segment (Phoenix scenes report location "location_phx"):
#   gcloud storage ls gs://waymo_open_dataset_v_1_4_3/individual_files/training/ | head
# Then use scripts/inspect_segment.sh to see location / weather / number of moving cars.
#
# NOTE: the bucket name above is the v1.4.3 layout; if Waymo has moved it, copy the exact path
# from the "Download" page after signing in.
set -euo pipefail
SEG=${1:?usage: download_segment.sh <segment-....tfrecord name or full gs:// path> [out_dir]}
OUT=${2:-data/raw}
mkdir -p "$OUT"
case "$SEG" in
  gs://*) URL="$SEG" ;;
  *) URL="gs://waymo_open_dataset_v_1_4_3/individual_files/training/$SEG" ;;
esac
gcloud storage cp "$URL" "$OUT/"
ls -lh "$OUT"
