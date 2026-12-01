"""gsplat rasterization wrapper, checkpoints and .ply export (3DGS / SuperSplat format)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

C0 = 0.28209479177387814  # SH band-0 constant


def rasterize(splats, c2w, Ks, width, height, sh_degree, render_mode="RGB", packed=True, absgrad=False,
              backgrounds=None, extra=None):
    """Render [C] cameras. ``extra`` is an optional dict with the same keys as the splat
    tensors (activated already: means, quats, scales(linear), opacities(0..1), colors[N,K,3])
    that gets concatenated, e.g. vehicle Gaussians for the current frame."""
    from gsplat import rasterization

    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opac = torch.sigmoid(splats["opacities"])
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    if extra is not None and len(extra["means"]) > 0:
        means = torch.cat([means, extra["means"]])
        quats = torch.cat([quats, extra["quats"]])
        scales = torch.cat([scales, extra["scales"]])
        opac = torch.cat([opac, extra["opacities"]])
        colors = torch.cat([colors, extra["colors"]])
    viewmats = torch.linalg.inv(c2w)
    return rasterization(
        means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
        viewmats=viewmats, Ks=Ks, width=int(width), height=int(height),
        sh_degree=sh_degree, packed=packed, absgrad=absgrad, render_mode=render_mode,
        backgrounds=backgrounds,
    )


def save_checkpoint(out: Path, step: int, splats, optimizers, appearance=None):
    out = Path(out)
    (out / "ckpts").mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "splats": {k: v.detach().cpu() for k, v in splats.items()},
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
    }
    if appearance is not None:
        payload["appearance"] = appearance.detach().cpu()
    path = out / "ckpts" / f"step_{step:06d}.pt"
    torch.save(payload, path)
    # keep only the 2 newest to save disk
    for old in sorted((out / "ckpts").glob("step_*.pt"))[:-2]:
        old.unlink()
    return path


def load_checkpoint(out: Path):
    ckpts = sorted((Path(out) / "ckpts").glob("step_*.pt"))
    if not ckpts:
        return None
    return torch.load(ckpts[-1], map_location="cpu", weights_only=False)


def export_ply(splats, path: Path):
    """Standard 3DGS PLY so the scene opens in SuperSplat / any splat viewer."""
    means = splats["means"].detach().cpu().numpy()
    n = len(means)
    sh0 = splats["sh0"].detach().cpu().numpy().reshape(n, 3)
    shN = splats["shN"].detach().cpu().numpy()  # [N, K-1, 3]
    f_rest = shN.transpose(0, 2, 1).reshape(n, -1)  # channel-major like the original 3DGS
    opac = splats["opacities"].detach().cpu().numpy().reshape(n, 1)
    scales = splats["scales"].detach().cpu().numpy()
    quats = splats["quats"].detach().cpu().numpy()
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    cols = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
            + [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity"]
            + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate([means, np.zeros_like(means), sh0, f_rest, opac, scales, quats], 1).astype(np.float32)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {c}\n" for c in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())
