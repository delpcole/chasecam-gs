# Setting up the Windows PC (RTX 4060 8 GB, 16 GB RAM)

The Waymo SDK only ships Linux wheels, and Difix is tested on Linux, so everything runs inside **WSL2 Ubuntu**. The GPU works inside WSL with no extra driver.

## 1. Windows side (once)

1. Update the **NVIDIA Game Ready / Studio driver** for Windows. Do *not* install a Linux NVIDIA driver inside WSL.
2. In PowerShell (admin): `wsl --install -d Ubuntu-22.04`, then reboot and create your Linux user.
3. Give WSL enough memory, plus swap. This is what stops SeedVR2 from taking the machine down. Create `C:\Users\<you>\.wslconfig`:
   ```ini
   [wsl2]
   memory=13GB
   swap=24GB
   processors=16
   ```
   Then run `wsl --shutdown` and reopen Ubuntu.
4. Check that the GPU is visible: `nvidia-smi` inside Ubuntu should list the RTX 4060.

> Keep the project **inside the Linux filesystem** (`~/chasecam-gs`), not under `/mnt/c/...`. Reading ~1000 images per epoch over `/mnt/c` is very slow.

## 2. Get the code

```bash
cd ~
git clone https://github.com/delpcole/chasecam-gs.git
cd chasecam-gs
scripts/setup_wsl.sh      # if it installs conda it will ask you to open a new shell and re-run
```

Expect ~30 to 40 GB of downloads and disk use: CUDA toolkit, 3 PyTorch installs, TensorFlow, and model weights on first use.

## 3. Waymo data

1. Go to https://waymo.com/open/, sign in with a Google account, and accept the **non-commercial** license.
2. Install the Google Cloud CLI in WSL (https://cloud.google.com/sdk/docs/install#deb) and run `gcloud auth login`.
3. Pick a segment. Many come from Phoenix and San Francisco; a sunny daytime Phoenix one with a few moving cars works best:
   ```bash
   gcloud storage ls gs://waymo_open_dataset_v_1_4_3/individual_files/training/ | head -50
   scripts/download_segment.sh segment-XXXX_with_camera_labels.tfrecord
   scripts/inspect_segment.sh data/raw/segment-XXXX_with_camera_labels.tfrecord
   ```
   If the bucket path has changed, copy the current one from Waymo's download page.

## 4. Run

```bash
scripts/run_all.sh data/raw/segment-XXXX_with_camera_labels.tfrecord phoenix01
```

Rough timings to expect on a 4060 (yours will vary):

| Stage | Time |
|---|---|
| extract | 5–10 min |
| train (30k steps) | 1–2.5 h |
| render (~600 frames @30 fps) | 10–30 min |
| Difix | 5–15 min |
| SeedVR2 | 30–90 min |

Look at `runs/<scene>/previews/*.jpg` while it trains (ground truth on the left, render on the right).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` in train | `--set train.max_gaussians=2500000 train.sh_degree=1` or `extract.downscale=3` (re-extract) |
| gsplat compile fails | Check that `nvcc --version` in the `chasecam` env says 12.4, then `pip install gsplat==1.5.3 --no-build-isolation` |
| Cars facing backwards | `python -m chasecam.preview_vehicle your.glb --mesh_forward -z` and change the config to match |
| Ego car floating / sunk | Tune `render.ego.forward_offset`; the height comes from the LiDAR ground estimate |
| Difix invents things | Lower `difix.timestep` (e.g. 99). Raise only `difix.car_timestep` |
| SeedVR2 dies / WSL freezes | Lower `seedvr2.chunk_frames=41 seedvr2.batch_size=9`; raise `swap` in `.wslconfig` |
| Waymo SDK import error | Use the `chasecam-waymo` env (Python 3.10); TF 2.12 doesn't support newer Pythons |
