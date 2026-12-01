"""Stage 6: encode frames to MP4, optionally next to the real camera / other stages.

    # single clip
    python -m chasecam.make_video --frames renders/seedvr2 --out chasecam.mp4
    # real FRONT camera | final chase cam  (great for LinkedIn)
    python -m chasecam.make_video --frames renders/seedvr2 --out compare.mp4 --with_reference
    # raw splat | difix | seedvr2 progression
    python -m chasecam.make_video --frames renders/raw renders/difix renders/seedvr2 --labels raw difix seedvr2 --out stages.mp4
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from .config import add_config_args, load_config


def label(img: Image.Image, text: str) -> Image.Image:
    if not text:
        return img
    d = ImageDraw.Draw(img)
    size = max(16, img.height // 28)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    pad = size // 2
    bbox = d.textbbox((pad, pad), text, font=font)
    d.rectangle((bbox[0] - pad // 2, bbox[1] - pad // 2, bbox[2] + pad // 2, bbox[3] + pad // 2), fill=(0, 0, 0))
    d.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return img


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--frames", nargs="+", required=True, help="one or more stage dirs (each with frames/ + frames.json)")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--with_reference", action="store_true", help="prepend the real FRONT camera")
    p.add_argument("--height", type=int, default=0, help="output panel height (default: first stage's)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = load_config(args.config, args.set)

    dirs = [Path(d) for d in args.frames]
    idx = [json.loads((d / "frames.json").read_text()) for d in dirs]
    fps = idx[0]["fps"]
    n = min(len(i["frames"]) for i in idx)
    labels = args.labels or ([""] * len(dirs))
    if args.with_reference:
        labels = ["real camera"] + (args.labels or ["reconstruction"] * len(dirs))
    H = args.height or idx[-1]["height"]

    tmp = Path(tempfile.mkdtemp())
    try:
        for k in tqdm(range(n), desc="compose"):
            panels = []
            if args.with_reference:
                panels.append(Image.open(idx[0]["frames"][k]["ref"]).convert("RGB"))
            for d, i in zip(dirs, idx):
                panels.append(Image.open(d / "frames" / i["frames"][k]["frame"]).convert("RGB"))
            panels = [p_.resize((int(round(p_.width * H / p_.height)) // 2 * 2, H), Image.LANCZOS) for p_ in panels]
            panels = [label(p_, t) if len(panels) > 1 else p_ for p_, t in zip(panels, labels)]
            canvas = Image.new("RGB", (sum(p_.width for p_ in panels), H))
            x = 0
            for p_ in panels:
                canvas.paste(p_, (x, 0))
                x += p_.width
            canvas.save(tmp / f"{k:05d}.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "%05d.png"),
                        "-c:v", "libx264", "-crf", str(cfg.video.crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", args.out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
