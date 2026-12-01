"""Stage 3: render the drive from a third-person chase camera.

* static street  = trained splat (with "ghost" Gaussians swept by moving cars pruned)
* moving cars    = Gaussian templates built from meshes, posed on Waymo's tracked boxes
* ego car        = same, posed from the ego trajectory

Everything goes through ONE gsplat call per frame, so occlusion between cars and
the street is handled by the rasterizer itself.

    python -m chasecam.render --scene data/scene --run runs/scene --out renders/raw
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .config import add_config_args, load_config
from .geometry import chase_camera_poses, interp_track, intrinsics_from_fov, quat_from_yaw, rot_z, yaw_of
from .splat_io import C0, load_checkpoint, rasterize
from .vehicles import build_template, color_for_track, pick_model


def qmul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


class Actor:
    """A Gaussian template on the GPU + its (interpolated) trajectory."""

    def __init__(self, tmpl, pos, yaw, visible, device, K_sh):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(device)
        self.means, self.quats, self.scales = t(tmpl.means), t(tmpl.quats), t(tmpl.scales)
        self.opac, self.rgb, self.normals = t(tmpl.opacity), t(tmpl.rgb), t(tmpl.normals)
        self.pos, self.yaw, self.visible = pos, yaw, visible
        self.K_sh = K_sh

    def at(self, i: int, sun: torch.Tensor):
        if not self.visible[i]:
            return None
        yaw = float(self.yaw[i])
        R = torch.from_numpy(rot_z(yaw)).float().to(self.means.device)
        means = self.means @ R.T + torch.from_numpy(self.pos[i]).float().to(self.means.device)
        q = torch.from_numpy(quat_from_yaw(yaw)).float().to(self.means.device).expand_as(self.quats)
        quats = qmul_t(q, self.quats)
        n_w = self.normals @ R.T
        lit = (n_w.abs().sum(-1, keepdim=True) > 0).float()
        shade = 0.5 + 0.55 * (n_w @ sun).clamp(min=0)[:, None]
        rgb = self.rgb * (lit * shade + (1 - lit))
        colors = torch.zeros(len(means), self.K_sh, 3, device=means.device)
        colors[:, 0] = (rgb.clamp(0, 1) - 0.5) / C0
        return dict(means=means, quats=quats, scales=self.scales, opacities=self.opac, colors=colors)


def prune_ghosts(splats, tracks, margin, bottom_clearance):
    """Remove scene Gaussians inside the volume swept by any moving vehicle (above the road)."""
    means = splats["means"].detach()
    keep = torch.ones(len(means), dtype=torch.bool, device=means.device)
    for tr in tracks:
        if not tr["dynamic"]:
            continue
        L, W, H = tr["dims"]
        centers = np.array([f["center"] for f in tr["frames"]])
        r = 0.5 * float(np.hypot(L, W)) + margin
        lo = torch.tensor(centers.min(0) - [r, r, H], device=means.device, dtype=means.dtype)
        hi = torch.tensor(centers.max(0) + [r, r, H], device=means.device, dtype=means.dtype)
        cand = ((means >= lo) & (means <= hi)).all(1).nonzero()[:, 0]
        if len(cand) == 0:
            continue
        pts = means[cand]
        hit = torch.zeros(len(cand), dtype=torch.bool, device=means.device)
        for f in tr["frames"]:
            c = torch.tensor(f["center"], device=means.device, dtype=means.dtype)
            cy, sy = np.cos(f["yaw"]), np.sin(f["yaw"])
            d = pts - c
            lx = d[:, 0] * cy + d[:, 1] * sy
            ly = -d[:, 0] * sy + d[:, 1] * cy
            hit |= ((lx.abs() <= L / 2 + margin) & (ly.abs() <= W / 2 + margin)
                    & (d[:, 2] <= H / 2 + margin) & (d[:, 2] >= -H / 2 + bottom_clearance))
        keep[cand[hit]] = False
    print(f"[render] ghost prune removed {(~keep).sum().item():,} Gaussians")
    return {k: v.detach()[keep] for k, v in splats.items()}


def nearest_front_image(meta, t):
    best = min(meta["frames"], key=lambda f: abs(f["timestamp"] - t))
    for c in best["cameras"]:
        if c["camera"] == "FRONT":
            return c["file"]
    return best["cameras"][0]["file"]


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--scene", required=True)
    p.add_argument("--run", required=True, help="training output dir (with ckpts/)")
    p.add_argument("--out", required=True)
    p.add_argument("--max_frames", type=int, default=0, help="debug: only render the first N frames")
    p.add_argument("--no_actors", action="store_true", help="render the empty street only")
    args = p.parse_args()
    full = load_config(args.config, args.set)
    rc = full.render
    device = torch.device("cuda")

    scene, out = Path(args.scene), Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "car_masks").mkdir(parents=True, exist_ok=True)
    meta = json.loads((scene / "meta.json").read_text())
    tracks = json.loads((scene / "tracks.json").read_text())

    ckpt = load_checkpoint(Path(args.run))
    if ckpt is None:
        raise SystemExit(f"No checkpoint in {args.run}/ckpts")
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    sh_degree = int(round(np.sqrt(splats["shN"].shape[1] + 1))) - 1
    K_sh = (sh_degree + 1) ** 2
    if rc.ghost_prune["enabled"]:
        splats = prune_ghosts(splats, tracks, rc.ghost_prune["margin"], rc.ghost_prune["bottom_clearance"])

    # ---------------------------------------------------------------- timeline
    ts = np.array([f["timestamp"] for f in meta["frames"]])
    t_rel = ts - ts[0]
    n_out = int(np.floor(t_rel[-1] * rc.fps)) + 1
    t_out = np.arange(n_out) / rc.fps
    if args.max_frames:
        t_out = t_out[: args.max_frames]
    ego_T = np.array([f["ego_pose"] for f in meta["frames"]])
    ego_pos_raw = ego_T[:, :3, 3]
    ego_yaw_raw = np.array([yaw_of(T[:3, :3]) for T in ego_T])
    ego_pos, ego_yaw, _ = interp_track(t_rel, ego_pos_raw, ego_yaw_raw, t_out)

    ch = rc.chase
    win = max(1, int(ch["smooth_seconds"] * rc.fps))
    c2ws = chase_camera_poses(ego_pos, ego_yaw, ch["distance"], ch["height"], ch["lookahead"],
                              ch["target_height"], win)
    K = intrinsics_from_fov(rc.width, rc.height, rc.fov_x)
    Ks = torch.tensor(K, dtype=torch.float32, device=device)[None]

    # ---------------------------------------------------------------- actors
    actors: list[Actor] = []
    ac = rc.actors
    ego = rc.ego
    if not args.no_actors:
        ego_dims = list(ego["dims"])
        ego_center = ego_pos + np.stack([np.cos(ego_yaw), np.sin(ego_yaw), np.zeros_like(ego_yaw)], 1) * ego["forward_offset"]
        ego_center[:, 2] = ego_pos[:, 2] + meta["ground_z"] + ego_dims[2] / 2
        tmpl = build_template(ego_dims, model=ego["model"] or None, mesh_up=ego["mesh_up"], mesh_forward=ego["mesh_forward"],
                              color=ego["color"], points_per_m2=ac["points_per_m2"] * 1.5,
                              max_points=int(ac["max_points_per_actor"] * 1.5), shadow=ac["shadow"], sensor_dome=True)
        actors.append(Actor(tmpl, ego_center, ego_yaw, np.ones(len(t_out), bool), device, K_sh))

        for tr in tqdm([t for t in tracks if t["dynamic"] and t["type"] == "TYPE_VEHICLE"], desc="actors"):
            fr = tr["frames"]
            t_src = np.array([t_rel[f["frame"]] for f in fr])
            pos, yaw, inside = interp_track(t_src, [f["center"] for f in fr], [f["yaw"] for f in fr], t_out)
            if not inside.any():
                continue
            model = pick_model(tr["id"], tr["dims"][0], ac)
            tmpl = build_template(tr["dims"], model=model, mesh_up=ac["mesh_up"], mesh_forward=ac["mesh_forward"],
                                  color=color_for_track(tr["id"]), points_per_m2=ac["points_per_m2"],
                                  max_points=ac["max_points_per_actor"], shadow=ac["shadow"],
                                  seed=int(hashlib.md5(tr["id"].encode()).hexdigest()[:8], 16))
            actors.append(Actor(tmpl, pos, yaw, inside, device, K_sh))
    print(f"[render] {len(actors)} actors, {len(t_out)} frames at {rc.fps} fps, "
          f"{len(splats['means']):,} street Gaussians")

    sun = torch.nn.functional.normalize(torch.tensor(rc.sun_dir, dtype=torch.float32, device=device), dim=0)
    bg = torch.tensor([[0.80, 0.86, 0.93]], device=device)
    index = []
    with torch.no_grad():
        for i in tqdm(range(len(t_out)), desc="render"):
            parts = [a.at(i, sun) for a in actors]
            parts = [x for x in parts if x is not None]
            extra = {k: torch.cat([x[k] for x in parts]) for k in parts[0]} if parts else None
            c2w = torch.tensor(c2ws[i], dtype=torch.float32, device=device)[None]
            img, alpha, _ = rasterize(splats, c2w, Ks, rc.width, rc.height, sh_degree, render_mode="RGB+ED",
                                      extra=extra, backgrounds=bg)
            rgb = img[0, ..., :3].clamp(0, 1)
            depth = img[0, ..., 3]
            # car mask: pixels where the cars-only render is in front of the full render
            mask = torch.zeros(rc.height, rc.width, device=device)
            if extra is not None:
                empty = {k: v[:0] for k, v in splats.items()}
                cimg, calpha, _ = rasterize(empty, c2w, Ks, rc.width, rc.height, sh_degree, render_mode="RGB+ED",
                                            extra=extra)
                cd = cimg[0, ..., 3]
                mask = ((calpha[0, ..., 0] > 0.5) & (cd <= depth + 0.25)).float()
            name = f"{i:05d}.png"
            Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8)).save(out / "frames" / name)
            Image.fromarray((mask.cpu().numpy() * 255).astype(np.uint8)).save(out / "car_masks" / name)
            index.append(dict(frame=name, time=float(t_out[i]), ref=str(scene / nearest_front_image(meta, ts[0] + t_out[i]))))
    (out / "frames.json").write_text(json.dumps(dict(fps=rc.fps, width=rc.width, height=rc.height, frames=index)))
    print(f"Done -> {out}/frames")


if __name__ == "__main__":
    main()
