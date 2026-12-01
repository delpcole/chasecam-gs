# chasecam-gs

**A third-person "chase cam" view of a real autonomous-vehicle drive, rebuilt from sensor logs on one consumer GPU.**

I took a 20-second drive from the [Waymo Open Dataset](https://waymo.com/open/) (5 cameras + 5 LiDARs) and re-rendered it from a virtual camera that follows *behind* the car, a view no sensor on the car ever captured. The static street is a 3D Gaussian splat. Moving traffic and the ego car are 3D models placed on Waymo's tracked bounding boxes. Two generative models then clean up the result.

<!-- Replace with your own render once it's done:
https://github.com/delpcole/chasecam-gs/assets/<id>/compare.mp4
-->
> 📹 *Result video goes here: `renders/<scene>/compare.mp4` (real front camera | reconstruction)*

## Pipeline

```mermaid
flowchart LR
    A[Waymo segment<br/>5 cams + LiDAR + 3D tracks] --> B[1 extract<br/>undistort, poses,<br/>dynamic masks, LiDAR depth]
    B --> C[2 train<br/>static 3DGS with gsplat<br/>moving objects masked out]
    C --> D[3 render<br/>chase camera + vehicle<br/>Gaussians on tracked boxes]
    D --> E[4 Difix<br/>single-step diffusion<br/>artifact cleanup]
    E --> F[5 SeedVR2<br/>temporal smoothing<br/>+ upscale, chunked]
    F --> G[6 video]
```

| Stage | Module | What it does |
|---|---|---|
| 1 | `chasecam.extract` | Reads the TFRecord. Undistorts and downsizes images, expresses all poses relative to frame 0, projects LiDAR into each image for depth supervision, and builds the init point cloud. Rasterises the 3D boxes of **moving** objects into per-image masks. |
| 2 | `chasecam.train` | Trains a static 3D Gaussian splat with [gsplat](https://github.com/nerfstudio-project/gsplat). L1 + SSIM on unmasked pixels only, sparse LiDAR depth loss, and per-camera exposure correction. Resumable and capped for 8 GB VRAM. Exports a `.ply` you can open in [SuperSplat](https://superspl.at/editor). |
| 3 | `chasecam.render` | Smooth chase-camera path from the ego trajectory, interpolated to 30 fps. Cars are meshes converted to surfel Gaussians and rendered **in the same rasterizer pass** as the street, so occlusion is exact. Also writes a per-frame car mask. |
| 4 | `chasecam.refine_difix` | [NVIDIA Difix](https://github.com/nv-tlabs/Difix3D) with the nearest real front-camera frame as reference. Optional stronger pass applied **only on car pixels**. |
| 5 | `chasecam.enhance_seedvr2` | [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) in overlapping chunks, **one process per chunk**, cross-faded back together. |
| 6 | `chasecam.make_video` | MP4s: final clip, side-by-side with the real camera, and a raw → Difix → SeedVR2 progression. |

## Problems I hit, and how this repo deals with them

**Ghost cars baked into the road.** A car that drives through the scene appears at a different place in every training image. A naive splat averages it into faint translucent copies along its path. Difix then "repairs" those smudges into ghost cars. Three fixes stack:
1. Moving objects' boxes are projected into every image and **excluded from the loss**. They're also removed from the LiDAR init cloud.
2. Before rendering, any Gaussian inside the **volume swept by a moving car** is deleted (`render.ghost_prune`), keeping a thin slab above the road so the asphalt survives.
3. "Moving" is decided per track over the whole clip, by displacement and speed. Parked cars stay in the splat, where they look photoreal.

**Inserted cars look pasted on.** A higher Difix strength blends them in but starts hallucinating elsewhere: new buildings, deleted cars. Here the renderer outputs a car mask, and Difix runs twice: gently on the full frame (`difix.timestep`), and more strongly only under the mask (`difix.car_timestep`), feather-blended. Cars also get a baked sun-direction shading and a soft contact shadow made of Gaussians.

**SeedVR2 crashing the machine.** SeedVR2 on the whole clip ran out of system RAM. Each chunk now runs in a fresh subprocess with block-swap and CPU offload, so a crash costs one chunk. Re-running skips the chunks that already finished.

**Compositing meshes into a splat.** Instead of a second renderer (OpenGL/nvdiffrast) plus depth compositing, every vehicle mesh is sampled into thin, normal-aligned "surfel" Gaussians. They're concatenated with the scene each frame and rendered in one `gsplat.rasterization` call.

## Hardware

Defaults target an **RTX 4060 8 GB / 16 GB RAM** (images at half resolution, SH degree 2, a 3.5M Gaussian cap, Q8 GGUF SeedVR2 with block swap). On 12 GB+ you can raise `extract.downscale=1` and `train.sh_degree=3`.

Runs on Linux or **Windows via WSL2**. See [docs/SETUP_PC.md](docs/SETUP_PC.md).

## Quick start

```bash
scripts/setup_wsl.sh                                    # once: conda envs, CUDA kernels, Difix, SeedVR2
gcloud auth login                                       # after accepting the Waymo license
scripts/download_segment.sh segment-XXXX_with_camera_labels.tfrecord
scripts/inspect_segment.sh data/raw/segment-XXXX_with_camera_labels.tfrecord
scripts/run_all.sh data/raw/segment-XXXX_with_camera_labels.tfrecord phoenix01
```

Each stage can also be run alone; see the docstring at the top of each module. Override any config value with `--set`, e.g.:

```bash
python -m chasecam.render --scene data/phoenix01 --run runs/phoenix01 --out renders/phoenix01/raw \
  --set render.chase.distance=12 render.ego.model=assets/ego.glb
```

Use your own car models (e.g. image → 3D with Tripo): see [assets/README.md](assets/README.md).

## Tests

Geometry, camera conventions, quaternion maths, vehicle templating and chunking are unit-tested. These run without a GPU:

```bash
pip install numpy scipy trimesh pyyaml pillow tqdm pytest && pytest -q
```

## Limitations / ideas

* Pedestrians and cyclists are masked out but not re-inserted (no models for them).
* Close-up cars are the weak spot. Dynamic Gaussian methods like [OmniRe / drivestudio](https://github.com/ziyc/drivestudio) or Street Gaussians learn per-actor Gaussians from the footage instead of using a stock mesh. That's the obvious next step.
* Rolling shutter is ignored (the per-image pose is used, which handles most of it).
* Rendering is offline (~seconds per frame), nowhere near real time.

## Credits & licenses

The code in this repo is MIT. The tools and data it uses come with their own terms, and several are **non-commercial**:

* Waymo Open Dataset: [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/). Don't commit dataset files to this repo.
* NVIDIA Difix: NVIDIA license, research / non-commercial use.
* gsplat (Apache-2.0), SeedVR2 by ByteDance Seed & the numz CLI wrapper (Apache-2.0).

Inspired by a LinkedIn post that rebuilt a Waymo drive in third person on an RTX 3080.
