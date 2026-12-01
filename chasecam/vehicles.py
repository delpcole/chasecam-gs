"""Turn vehicle meshes into Gaussian "templates" so cars render in the *same*
rasterizer pass as the street splat. Depth ordering / occlusion with the scene
then comes for free, with no separate mesh renderer or compositing step.

A template lives in the object frame: x forward, y left, z up, centred on the
3D box centre, scaled to the tracked box dimensions.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import normalize, quat_from_z_to

AXES = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}


@dataclass
class GaussianTemplate:
    means: np.ndarray    # [M,3] object frame
    quats: np.ndarray    # [M,4] wxyz
    scales: np.ndarray   # [M,3] linear
    opacity: np.ndarray  # [M]
    rgb: np.ndarray      # [M,3] float 0..1
    normals: np.ndarray  # [M,3] (zeros for shadow splats -> unshaded)

    def __len__(self):
        return len(self.means)

    @staticmethod
    def concat(ts: list["GaussianTemplate"]) -> "GaussianTemplate":
        return GaussianTemplate(*[np.concatenate([getattr(t, f) for t in ts]) for f in
                                  ("means", "quats", "scales", "opacity", "rgb", "normals")])


# --------------------------------------------------------------------------- meshes
def axis_rotation(mesh_up: str, mesh_forward: str) -> np.ndarray:
    """Rotation taking mesh coords to object frame (forward->+x, up->+z)."""
    f, u = np.array(AXES[mesh_forward], float), np.array(AXES[mesh_up], float)
    if abs(f @ u) > 1e-6:
        raise ValueError("mesh_up and mesh_forward must be perpendicular")
    l = np.cross(u, f)
    return np.stack([f, l, u])  # rows


def procedural_car(color=(180, 30, 30), dims=(4.6, 1.9, 1.5), sensor_dome: bool = False):
    """Low-poly car out of boxes + cylinders. Good enough as a default actor and
    easy to swap for a real .glb later."""
    import trimesh

    L, W, H = dims
    parts = []
    body_col = np.array(list(color) + [255], np.uint8)
    glass = np.array([30, 35, 45, 255], np.uint8)
    tyre = np.array([20, 20, 20, 255], np.uint8)
    wheel_r = 0.17 * H + 0.1

    def colored(m, c):
        m.visual.face_colors = np.tile(c, (len(m.faces), 1))
        return m

    body_h = 0.45 * H
    body = trimesh.creation.box(extents=[L, W, body_h])
    body.apply_translation([0, 0, wheel_r * 0.8 + body_h / 2])
    parts.append(colored(body, body_col))
    cabin_h = H - (wheel_r * 0.8 + body_h)
    cabin = trimesh.creation.box(extents=[0.55 * L, 0.88 * W, cabin_h])
    cabin.apply_translation([-0.05 * L, 0, wheel_r * 0.8 + body_h + cabin_h / 2])
    parts.append(colored(cabin, glass))
    roof = trimesh.creation.box(extents=[0.45 * L, 0.86 * W, 0.04])
    roof.apply_translation([-0.07 * L, 0, H - 0.02])
    parts.append(colored(roof, body_col))
    for sx in (0.32 * L, -0.32 * L):
        for sy in (W / 2 - 0.12, -W / 2 + 0.12):
            wh = trimesh.creation.cylinder(radius=wheel_r, height=0.24, sections=20)
            wh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            wh.apply_translation([sx, sy, wheel_r])
            parts.append(colored(wh, tyre))
    if sensor_dome:
        dome = trimesh.creation.cylinder(radius=0.22, height=0.3, sections=24)
        dome.apply_translation([-0.07 * L, 0, H + 0.15])
        parts.append(colored(dome, np.array([25, 25, 25, 255], np.uint8)))
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_translation([0, 0, -H / 2 - 0.0])  # centre the box vertically (bottom at -H/2)
    return mesh


def load_mesh(path: str, mesh_up: str = "+y", mesh_forward: str = "+z"):
    import trimesh

    m = trimesh.load(path, force="mesh", process=False)
    R = axis_rotation(mesh_up, mesh_forward)
    T = np.eye(4)
    T[:3, :3] = R
    m.apply_transform(T)
    return m


def fit_to_box(mesh, dims, mode: str = "per_axis"):
    lo, hi = mesh.bounds
    mesh.apply_translation(-(lo + hi) / 2)
    size = np.maximum(hi - lo, 1e-6)
    s = np.asarray(dims, float) / size
    if mode == "uniform":
        s = np.full(3, s.min())
    S = np.diag(list(s) + [1.0])
    mesh.apply_transform(S)
    return mesh


def _face_colors_at(mesh, face_idx, points):
    """Per-sample RGB (0..1) from vertex/face colours or a texture."""
    import trimesh

    vis = mesh.visual
    try:
        if getattr(vis, "kind", None) == "texture":
            vis = vis.to_color()  # bakes texture -> vertex colours
        if getattr(vis, "kind", None) == "vertex":
            tri = mesh.triangles[face_idx]
            bary = trimesh.triangles.points_to_barycentric(tri, points)
            vc = np.asarray(vis.vertex_colors)[:, :3].astype(float) / 255
            fv = mesh.faces[face_idx]
            return np.einsum("nk,nkc->nc", np.clip(bary, 0, 1), vc[fv])
        if getattr(vis, "kind", None) == "face":
            return np.asarray(vis.face_colors)[face_idx, :3].astype(float) / 255
    except Exception as e:  # pragma: no cover - depends on asset
        print(f"[vehicles] colour lookup failed ({e}); using grey")
    return np.full((len(face_idx), 3), 0.6)


def mesh_to_gaussians(mesh, points_per_m2: float = 1600, max_points: int = 90000, seed: int = 0,
                      opacity: float = 0.98) -> GaussianTemplate:
    import trimesh

    area = float(mesh.area)
    n = int(np.clip(area * points_per_m2, 2000, max_points))
    pts, face_idx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    normals = normalize(mesh.face_normals[face_idx])
    rgb = _face_colors_at(mesh, face_idx, pts)
    s = np.sqrt(area / n) * 0.75
    scales = np.tile([s, s, s * 0.08], (n, 1))
    return GaussianTemplate(means=pts.astype(np.float32), quats=quat_from_z_to(normals).astype(np.float32),
                            scales=scales.astype(np.float32), opacity=np.full(n, opacity, np.float32),
                            rgb=rgb.astype(np.float32), normals=normals.astype(np.float32))


def blob_shadow(dims, n_side: int = 28, strength: float = 0.55) -> GaussianTemplate:
    """Soft dark ellipse under the car: cheap contact shadow, big realism win."""
    L, W, H = dims
    xs = np.linspace(-0.6, 0.6, n_side)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    r2 = (gx / 0.6) ** 2 + (gy / 0.6) ** 2
    keep = r2 <= 1.0
    gx, gy, r2 = gx[keep], gy[keep], r2[keep]
    m = len(gx)
    means = np.stack([gx * L * 1.05, gy * W * 1.1, np.full(m, -H / 2 + 0.03)], 1)
    step = 1.2 / (n_side - 1)
    scales = np.tile([step * L * 0.9, step * W * 0.9, 0.01], (m, 1))
    opac = strength * (1 - r2) ** 1.5
    return GaussianTemplate(means=means.astype(np.float32), quats=np.tile([1, 0, 0, 0], (m, 1)).astype(np.float32),
                            scales=scales.astype(np.float32), opacity=opac.astype(np.float32),
                            rgb=np.zeros((m, 3), np.float32), normals=np.zeros((m, 3), np.float32))


def color_for_track(track_id: str) -> tuple[int, int, int]:
    palette = [(200, 200, 205), (25, 25, 28), (120, 125, 130), (160, 20, 25), (20, 50, 120),
               (235, 235, 235), (60, 70, 60), (150, 150, 155), (90, 20, 20), (30, 80, 140)]
    h = int(hashlib.md5(track_id.encode()).hexdigest(), 16)
    return palette[h % len(palette)]


def build_template(dims, *, model: str | None, mesh_up: str, mesh_forward: str, color, points_per_m2: float,
                   max_points: int, shadow: bool, sensor_dome: bool = False, seed: int = 0) -> GaussianTemplate:
    if model:
        mesh = load_mesh(model, mesh_up, mesh_forward)
    else:
        mesh = procedural_car(color=color, dims=dims, sensor_dome=sensor_dome)
    mesh = fit_to_box(mesh, dims)
    t = mesh_to_gaussians(mesh, points_per_m2, max_points, seed=seed)
    if shadow:
        t = GaussianTemplate.concat([blob_shadow(dims), t])
    return t


def pick_model(track_id: str, length: float, actors_cfg) -> str | None:
    pool = list(actors_cfg.get("truck_models") or []) if length >= actors_cfg.get("truck_min_length", 6.5) else []
    pool = pool or list(actors_cfg.get("models") or [])
    pool = [p for p in pool if Path(p).exists()]
    if not pool:
        return None
    h = int(hashlib.md5(track_id.encode()).hexdigest(), 16)
    return pool[h % len(pool)]
