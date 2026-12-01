"""Stage 4: clean up splat artifacts in the chase-cam frames with NVIDIA Difix.

Uses the reference-image variant (nvidia/difix_ref): each rendered frame is
paired with the real FRONT camera image closest in time, which looks roughly
the same way as the chase camera.

Optional two-strength trick (`difix.car_timestep > 0`): a gentle pass for the
whole frame + a stronger pass blended ONLY over car pixels (mask from the
renderer). Strong enough to make the inserted cars blend in, without letting the
diffusion model invent buildings or delete cars elsewhere in the frame.

Run inside the `chasecam-difix` env:
    python -m chasecam.refine_difix --renders renders/raw --out renders/difix --difix_repo third_party/Difix3D
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm

from .config import add_config_args, load_config


def center_crop_to(img: Image.Image, w: int, h: int) -> Image.Image:
    sw, sh = img.size
    target = w / h
    if sw / sh > target:
        nw = int(sh * target)
        img = img.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    else:
        nh = int(sw / target)
        img = img.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    return img.resize((w, h), Image.LANCZOS)


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--renders", required=True, help="output dir of chasecam.render")
    p.add_argument("--out", required=True)
    p.add_argument("--difix_repo", default="third_party/Difix3D")
    args = p.parse_args()
    cfg = load_config(args.config, args.set).difix

    sys.path.insert(0, str(Path(args.difix_repo) / "src"))
    import torch
    from pipeline_difix import DifixPipeline  # from the Difix3D repo

    renders, out = Path(args.renders), Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    index = json.loads((renders / "frames.json").read_text())
    W, H = index["width"], index["height"]
    assert W % 8 == 0 and H % 8 == 0, "Difix needs width/height divisible by 8"

    pipe = DifixPipeline.from_pretrained(cfg.model, trust_remote_code=True)
    pipe.to("cuda")
    if cfg.dtype == "fp16":
        pipe.to(dtype=torch.float16)
    pipe.set_progress_bar_config(disable=True)
    use_ref = "ref" in cfg.model

    def run(img, ref, t):
        kw = dict(image=img, num_inference_steps=1, timesteps=[int(t)], guidance_scale=0.0)
        if use_ref:
            kw["ref_image"] = ref
        res = pipe(cfg.prompt, **kw).images[0]
        return res.resize((W, H), Image.LANCZOS) if res.size != (W, H) else res

    for fr in tqdm(index["frames"], desc="difix"):
        dst = out / "frames" / fr["frame"]
        if dst.exists():
            continue  # resumable
        img = Image.open(renders / "frames" / fr["frame"]).convert("RGB")
        ref = center_crop_to(Image.open(fr["ref"]).convert("RGB"), W, H) if use_ref else None
        with torch.no_grad():
            base = run(img, ref, cfg.timestep)
            if cfg.car_timestep and cfg.car_timestep > 0:
                mpath = renders / "car_masks" / fr["frame"]
                if mpath.exists():
                    m = Image.open(mpath).convert("L").filter(ImageFilter.GaussianBlur(cfg.mask_feather_px))
                    if np.asarray(m).max() > 0:
                        strong = run(img, ref, cfg.car_timestep)
                        base = Image.composite(strong, base, m)
        base.save(dst)

    (out / "frames.json").write_text(json.dumps(index))
    print(f"Done -> {out}/frames")


if __name__ == "__main__":
    main()
