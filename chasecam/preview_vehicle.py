"""Check a vehicle model's orientation before a long render.

Converts the mesh to Gaussians exactly like the renderer does and saves a
top-down + side scatter plot. The car's nose should point RIGHT (+x) in both.

    python -m chasecam.preview_vehicle assets/ego.glb --mesh_up +y --mesh_forward +z --out ego_preview.png
    python -m chasecam.preview_vehicle procedural --out proc.png
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from .vehicles import build_template


def splat_plot(xy: np.ndarray, rgb: np.ndarray, size=(600, 300), extent=(3.0, 1.5)) -> Image.Image:
    img = Image.new("RGB", size, (245, 245, 245))
    d = ImageDraw.Draw(img)
    w, h = size
    for (x, y), c in zip(xy, (np.clip(rgb, 0, 1) * 255).astype(int)):
        px = int((x / extent[0] * 0.5 + 0.5) * w)
        py = int((0.5 - y / extent[1] * 0.5) * h)
        d.point((px, py), fill=tuple(c))
    d.text((w - 60, h // 2), "front ->", fill=(200, 0, 0))
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="mesh path or 'procedural'")
    p.add_argument("--mesh_up", default="+y")
    p.add_argument("--mesh_forward", default="+z")
    p.add_argument("--dims", nargs=3, type=float, default=[4.7, 2.05, 1.6])
    p.add_argument("--out", default="vehicle_preview.png")
    a = p.parse_args()
    t = build_template(a.dims, model=None if a.model == "procedural" else a.model, mesh_up=a.mesh_up,
                       mesh_forward=a.mesh_forward, color=(200, 40, 40), points_per_m2=800, max_points=40000,
                       shadow=False, sensor_dome=True)
    order_top = np.argsort(t.means[:, 2])           # draw low points first
    order_side = np.argsort(-t.means[:, 1])         # draw far side first
    top = splat_plot(t.means[order_top][:, [0, 1]], t.rgb[order_top])
    side = splat_plot(t.means[order_side][:, [0, 2]], t.rgb[order_side])
    canvas = Image.new("RGB", (600, 620), "white")
    canvas.paste(top, (0, 0))
    canvas.paste(side, (0, 320))
    ImageDraw.Draw(canvas).text((5, 302), f"top view (above) / side view (below)  {len(t):,} Gaussians", fill=(0, 0, 0))
    canvas.save(a.out)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
