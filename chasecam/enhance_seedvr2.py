"""Stage 5: temporal smoothing + upscale with ByteDance SeedVR2.

SeedVR2 on a long clip can take the whole machine down (RAM, not just VRAM).
So we cut the sequence into overlapping chunks, run each chunk in its OWN
process (memory is fully released between chunks, a crash only loses one
chunk, and re-running skips finished chunks), then cross-fade the overlaps.

Runs from the `chasecam` env; SeedVR2 itself runs in its own venv:
    python -m chasecam.enhance_seedvr2 --frames renders/difix --out renders/seedvr2 \
        --seedvr2_repo third_party/seedvr2 --seedvr2_python third_party/seedvr2/.venv/bin/python
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import add_config_args, load_config


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, args)], check=True)


def chunk_ranges(n: int, size: int, overlap: int):
    if n <= size:
        return [(0, n)]
    step = size - overlap
    out, s = [], 0
    while True:
        e = min(s + size, n)
        out.append((max(0, e - size), e))
        if e == n:
            return out
        s += step


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--frames", required=True, help="dir containing frames/ and frames.json")
    p.add_argument("--out", required=True)
    p.add_argument("--seedvr2_repo", default="third_party/seedvr2")
    p.add_argument("--seedvr2_python", default="third_party/seedvr2/.venv/bin/python")
    p.add_argument("--retries", type=int, default=1)
    args = p.parse_args()
    cfg = load_config(args.config, args.set).seedvr2

    src, out = Path(args.frames), Path(args.out)
    work = out / "chunks"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "frames.json").read_text())
    names = [f["frame"] for f in index["frames"]]
    fps = index["fps"]
    ranges = chunk_ranges(len(names), int(cfg.chunk_frames), int(cfg.overlap_frames))
    print(f"{len(names)} frames -> {len(ranges)} chunks of <= {cfg.chunk_frames}")

    repo = Path(args.seedvr2_repo).resolve()
    py = Path(args.seedvr2_python).resolve()
    chunk_frames: list[list[Path]] = []
    for ci, (s, e) in enumerate(ranges):
        cdir = work / f"chunk_{ci:03d}"
        done_dir = cdir / "out_frames"
        if done_dir.exists() and len(list(done_dir.glob("*.png"))) >= (e - s):
            chunk_frames.append(sorted(done_dir.glob("*.png"))[: e - s])
            continue
        (cdir / "in").mkdir(parents=True, exist_ok=True)
        for j, n in enumerate(names[s:e]):
            shutil.copy(src / "frames" / n, cdir / "in" / f"{j:05d}.png")
        in_mp4, out_mp4 = cdir / "in.mp4", cdir / "out.mp4"
        ffmpeg("-framerate", fps, "-i", cdir / "in" / "%05d.png", "-c:v", "libx264", "-crf", 10,
               "-pix_fmt", "yuv420p", in_mp4)
        cmd = [str(py), "inference_cli.py", str(in_mp4.resolve()), "--output", str(out_mp4.resolve()),
               "--dit_model", cfg.model, "--resolution", str(cfg.resolution), "--batch_size", str(cfg.batch_size),
               "--temporal_overlap", "3", "--prepend_frames", "4", "--color_correction", "lab"]
        if cfg.low_vram:
            cmd += ["--blocks_to_swap", "32", "--swap_io_components", "--dit_offload_device", "cpu",
                    "--vae_offload_device", "cpu", "--vae_encode_tiled", "--vae_decode_tiled"]
        for attempt in range(args.retries + 1):
            print(f"[seedvr2] chunk {ci+1}/{len(ranges)} frames {s}-{e} (attempt {attempt+1})")
            r = subprocess.run(cmd, cwd=repo)
            if r.returncode == 0 and out_mp4.exists():
                break
        else:
            raise SystemExit(f"SeedVR2 failed on chunk {ci}. Try smaller seedvr2.chunk_frames / batch_size.")
        done_dir.mkdir(exist_ok=True)
        ffmpeg("-i", out_mp4, done_dir / "%05d.png")
        shutil.rmtree(cdir / "in")
        chunk_frames.append(sorted(done_dir.glob("*.png"))[: e - s])

    # ---------------------------------------------------------------- stitch with cross-fades
    final: list[np.ndarray | Path | None] = [None] * len(names)
    for ci, ((s, e), files) in enumerate(zip(ranges, chunk_frames)):
        prev_end = ranges[ci - 1][1] if ci > 0 else s
        ov_len = max(0, prev_end - s)  # frames shared with the previous chunk
        for j, f in enumerate(files):
            k = s + j
            if final[k] is None or ov_len == 0:
                final[k] = f
                continue
            # overlap: linear ramp from the previous chunk to this one
            w = (k - s + 1) / (ov_len + 1)
            a_img = Image.open(final[k]) if isinstance(final[k], Path) else None
            a = np.asarray(a_img.convert("RGB"), np.float32) if a_img is not None else final[k]
            b_img = Image.open(f)
            if b_img.size != (a.shape[1], a.shape[0]):
                b_img = b_img.resize((a.shape[1], a.shape[0]), Image.LANCZOS)
            final[k] = a * (1 - w) + np.asarray(b_img.convert("RGB"), np.float32) * w
    for k, item in enumerate(tqdm(final, desc="stitch")):
        dst = out / "frames" / names[k]
        if isinstance(item, Path):
            shutil.copy(item, dst)
        else:
            Image.fromarray(np.clip(item, 0, 255).astype(np.uint8)).save(dst)
    first = Image.open(out / "frames" / names[0])
    index = dict(index, width=first.width, height=first.height)
    (out / "frames.json").write_text(json.dumps(index))
    print(f"Done -> {out}/frames ({first.width}x{first.height})")


if __name__ == "__main__":
    main()
