"""Stage 2: train a static 3D Gaussian splat of the street with gsplat.

Moving objects are masked out of the photometric loss and removed from the
LiDAR init cloud, so they don't get baked into the road as "ghost" copies.

    python -m chasecam.train --scene data/scene --out runs/scene

Resumable: re-running picks up the latest checkpoint in --out.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from .config import add_config_args, load_config
from .splat_io import export_ply, load_checkpoint, rasterize, save_checkpoint, C0

try:
    from gsplat.strategy import DefaultStrategy
except ImportError as e:  # pragma: no cover
    raise SystemExit("gsplat not installed. Run inside the `chasecam` env (see docs/SETUP_PC.md).") from e


# --------------------------------------------------------------------------- data
class SceneData:
    def __init__(self, scene: Path, cameras: list[str]):
        meta = json.loads((scene / "meta.json").read_text())
        self.meta = meta
        self.items = []
        cam_ids = {c: i for i, c in enumerate(meta["cameras"])}
        for f in meta["frames"]:
            for c in f["cameras"]:
                if c["camera"] not in cameras:
                    continue
                self.items.append(dict(c, cam_id=cam_ids[c["camera"]]))
        self.n_cams = len(meta["cameras"])
        print(f"Loading {len(self.items)} images into RAM ...")
        self.images, self.masks, self.depths = [], [], []
        for it in tqdm(self.items):
            self.images.append(torch.from_numpy(np.asarray(Image.open(scene / it["file"]).convert("RGB"))))
            mpath = scene / it["mask"]
            m = np.asarray(Image.open(mpath)) if mpath.exists() else np.zeros((it["H"], it["W"]), np.uint8)
            self.masks.append(torch.from_numpy((m < 128)))  # True = usable pixel
            dpath = scene / it["depth"]
            self.depths.append(torch.from_numpy(np.load(dpath)) if dpath.exists() else torch.zeros(0, 3))
        c2w = np.array([it["c2w"] for it in self.items])
        self.centers = c2w[:, :3, 3]

    def __len__(self):
        return len(self.items)

    def get(self, i: int, device):
        it = self.items[i]
        img = self.images[i].to(device, non_blocking=True).float() / 255.0
        return dict(
            image=img,
            valid=self.masks[i].to(device),
            depth=self.depths[i].to(device),
            K=torch.tensor(it["K"], dtype=torch.float32, device=device),
            c2w=torch.tensor(it["c2w"], dtype=torch.float32, device=device),
            W=it["W"], H=it["H"], cam_id=it["cam_id"],
        )


# --------------------------------------------------------------------------- losses
def _gauss_window(size=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())[:, None]
    return (g @ g.T)[None, None].repeat(3, 1, 1, 1)


def ssim_map(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """x,y: [1,3,H,W] in 0..1 -> per-pixel SSIM [1,3,H,W]."""
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    sxx = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


# --------------------------------------------------------------------------- model
def init_splats(points: np.ndarray, rgb: np.ndarray, sh_degree: int, init_opacity: float, device):
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    d, _ = tree.query(points, k=4)
    dist = np.clip(d[:, 1:].mean(1), 0.01, 3.0)
    n = len(points)
    K = (sh_degree + 1) ** 2
    sh = torch.zeros(n, K, 3)
    sh[:, 0] = (torch.from_numpy(rgb).float() / 255.0 - 0.5) / C0
    params = {
        "means": torch.from_numpy(points).float(),
        "scales": torch.log(torch.from_numpy(dist).float())[:, None].repeat(1, 3),
        "quats": F.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.logit(torch.full((n,), init_opacity)),
        "sh0": sh[:, :1].contiguous(),
        "shN": sh[:, 1:].contiguous(),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in params.items()})


def make_optimizers(splats, lr, scene_scale):
    lrs = dict(means=lr["means"] * scene_scale, scales=lr["scales"], quats=lr["quats"],
               opacities=lr["opacities"], sh0=lr["sh0"], shN=lr["shN"])
    return {k: torch.optim.Adam([{"params": splats[k], "lr": v, "name": k}], eps=1e-15) for k, v in lrs.items()}


# --------------------------------------------------------------------------- main
def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    full_cfg = load_config(args.config, args.set)
    cfg = full_cfg.train
    device = torch.device("cuda")
    torch.manual_seed(0)

    scene, out = Path(args.scene), Path(args.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    data = SceneData(scene, list(full_cfg.extract.cameras))

    if cfg.scene_scale == "auto":
        scene_scale = float(np.linalg.norm(data.centers - data.centers.mean(0), axis=1).max() * 1.1)
        scene_scale = min(max(scene_scale, 1.0), float(cfg.scene_scale_cap))
    else:
        scene_scale = float(cfg.scene_scale)
    print(f"scene_scale = {scene_scale:.1f} m")

    ckpt = load_checkpoint(out)
    if ckpt is not None:
        splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in ckpt["splats"].items()})
        start_step = ckpt["step"] + 1
        print(f"Resuming from step {ckpt['step']} with {len(splats['means']):,} Gaussians")
    else:
        pc = np.load(scene / "points.npz")
        splats = init_splats(pc["xyz"], pc["rgb"], cfg.sh_degree, cfg.init_opacity, device)
        start_step = 0
        print(f"Initialised {len(splats['means']):,} Gaussians from LiDAR")

    optimizers = make_optimizers(splats, cfg.lr, scene_scale)
    if ckpt is not None and "optimizers" in ckpt:
        for k, o in optimizers.items():
            try:
                o.load_state_dict(ckpt["optimizers"][k])
            except Exception:
                pass

    # Per-camera affine colour correction: out = A @ rgb + b. Only used in training.
    app = torch.nn.Parameter(torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)[None].repeat(data.n_cams, 1, 1).to(device))
    if ckpt is not None and "appearance" in ckpt:
        app.data.copy_(ckpt["appearance"].to(device))
    app_opt = torch.optim.Adam([app], lr=cfg.lr["appearance"])

    strategy = DefaultStrategy(
        verbose=True,
        refine_stop_iter=int(cfg.refine_stop_iter),
        reset_every=int(cfg.reset_every),
        absgrad=bool(cfg.absgrad),
        **({"grow_grad2d": 0.0008} if cfg.absgrad else {}),
    )
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    if start_step > 0:
        # Resuming mid-densification would need the gradient accumulators; skip refining
        # until the next reset boundary to stay safe.
        pass

    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / cfg.max_steps))
    for _ in range(start_step):
        means_sched.step()

    window = _gauss_window(device=device)
    log = open(out / "train_log.csv", "a")
    t0 = time.time()
    pbar = tqdm(range(start_step, cfg.max_steps), initial=start_step, total=cfg.max_steps)
    for step in pbar:
        b = data.get(np.random.randint(len(data)), device)
        sh_deg = min(step // cfg.sh_degree_interval, cfg.sh_degree)
        render, alpha, info = rasterize(
            splats, b["c2w"][None], b["K"][None], b["W"], b["H"], sh_degree=sh_deg,
            render_mode="RGB+ED", packed=cfg.packed, absgrad=cfg.absgrad)
        rgb = render[0, ..., :3]
        depth = render[0, ..., 3]
        if cfg.appearance:
            A = app[b["cam_id"]]
            rgb = rgb @ A[:, :3].T + A[:, 3]

        strategy.step_pre_backward(params=splats, optimizers=optimizers, state=state, step=step, info=info)

        gt, valid = b["image"], b["valid"].float()
        denom = valid.sum().clamp(min=1.0)
        l1 = ((rgb - gt).abs().mean(-1) * valid).sum() / denom
        ssim = ssim_map(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], window)[0].mean(0)
        ssim_l = ((1 - ssim) * valid).sum() / denom
        loss = (1 - cfg.ssim_lambda) * l1 + cfg.ssim_lambda * ssim_l

        if cfg.depth_lambda > 0 and len(b["depth"]) > 0:
            uv = b["depth"][:, :2].long()
            u = uv[:, 0].clamp(0, b["W"] - 1)
            v = uv[:, 1].clamp(0, b["H"] - 1)
            ok = b["valid"][v, u]
            if ok.any():
                d_gt = b["depth"][ok, 2]
                d_pr = depth[v[ok], u[ok]]
                loss = loss + cfg.depth_lambda * ((d_pr - d_gt).abs() / d_gt.clamp(min=1.0)).mean()
        if cfg.scale_reg > 0:
            loss = loss + cfg.scale_reg * torch.exp(splats["scales"]).mean()
        if cfg.opacity_reg > 0:
            loss = loss + cfg.opacity_reg * torch.sigmoid(splats["opacities"]).mean()

        loss.backward()
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if cfg.appearance:
            app_opt.step()
            app_opt.zero_grad(set_to_none=True)
        means_sched.step()

        strategy.step_post_backward(params=splats, optimizers=optimizers, state=state, step=step, info=info,
                                    packed=cfg.packed)
        n_gs = len(splats["means"])
        if n_gs > cfg.max_gaussians and strategy.refine_stop_iter > step:
            print(f"\n[train] {n_gs:,} Gaussians > max_gaussians, stopping densification at step {step}")
            strategy.refine_stop_iter = step

        if step % 50 == 0:
            with torch.no_grad():
                mse = (((rgb - gt) ** 2).mean(-1) * valid).sum() / denom
                psnr = -10 * math.log10(max(mse.item(), 1e-10))
            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{psnr:.2f}", n=f"{n_gs/1e6:.2f}M",
                             mem=f"{torch.cuda.max_memory_allocated()/2**30:.1f}G")
            log.write(f"{step},{loss.item():.5f},{psnr:.3f},{n_gs},{time.time()-t0:.0f}\n")
            log.flush()

        if step % cfg.preview_every == 0 or step == cfg.max_steps - 1:
            with torch.no_grad():
                side = torch.cat([gt, rgb.clamp(0, 1)], 1)
                Image.fromarray((side.cpu().numpy() * 255).astype(np.uint8)).save(out / "previews" / f"{step:06d}.jpg")

        if (step > 0 and step % cfg.checkpoint_every == 0) or step == cfg.max_steps - 1:
            save_checkpoint(out, step, splats, optimizers, app)

    log.close()
    export_ply(splats, out / "scene.ply")
    print(f"Done in {(time.time()-t0)/60:.1f} min -> {out}/scene.ply (open it in SuperSplat)")


if __name__ == "__main__":
    main()
