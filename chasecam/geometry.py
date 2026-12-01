"""Pure-numpy geometry helpers. No torch / tensorflow imports so this is testable anywhere.

Conventions
-----------
* World frame: the Waymo vehicle frame of the *first* frame of the segment
  (x forward, y left, z up). All poses are re-expressed relative to it so we
  never train on huge UTM-like coordinates.
* Cameras: OpenCV convention (x right, y down, z forward). ``c2w`` is a 4x4
  camera-to-world matrix, ``w2c`` its inverse.
* Quaternions: (w, x, y, z), the order gsplat expects.
"""
from __future__ import annotations

import numpy as np

# Maps OpenCV camera coords -> Waymo camera coords (x fwd, y left, z up).
# p_waymo = CV_TO_WAYMO_CAM @ p_cv
CV_TO_WAYMO_CAM = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


# --------------------------------------------------------------------------- basics
def rot_z(yaw: float | np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(R: np.ndarray) -> float:
    """Heading of a rotation matrix around world z."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), eps)


# --------------------------------------------------------------------------- boxes
def box_corners(center, dims, yaw) -> np.ndarray:
    """8 corners (8,3) of an upright box. dims = (length, width, height) along (x, y, z)."""
    l, w, h = dims
    x = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    z = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * h / 2
    local = np.stack([x, y, z], 1)
    return local @ rot_z(yaw).T + np.asarray(center)


def box_surface_points(center, dims, yaw, n_per_edge: int = 8) -> np.ndarray:
    """Dense samples on the 6 faces of a box (used to rasterise masks robustly
    even when the box straddles the camera near plane)."""
    l, w, h = dims
    t = np.linspace(-0.5, 0.5, n_per_edge)
    a, b = np.meshgrid(t, t, indexing="ij")
    a, b = a.ravel(), b.ravel()
    faces = []
    for s in (-0.5, 0.5):
        faces.append(np.stack([np.full_like(a, s) * l, a * w, b * h], 1))
        faces.append(np.stack([a * l, np.full_like(a, s) * w, b * h], 1))
        faces.append(np.stack([a * l, b * w, np.full_like(a, s) * h], 1))
    local = np.concatenate(faces, 0)
    return local @ rot_z(yaw).T + np.asarray(center)


def points_in_box(points, center, dims, yaw, margin: float = 0.0, bottom_clearance: float = 0.0) -> np.ndarray:
    """Boolean mask of points inside an upright box.

    ``bottom_clearance`` raises the bottom face so road surface right under a
    car is *not* counted as inside (we never want to delete the road)."""
    local = (np.asarray(points) - np.asarray(center)) @ rot_z(yaw)  # == R^T (p - c)
    l, w, h = dims
    return (
        (np.abs(local[:, 0]) <= l / 2 + margin)
        & (np.abs(local[:, 1]) <= w / 2 + margin)
        & (local[:, 2] <= h / 2 + margin)
        & (local[:, 2] >= -h / 2 + bottom_clearance)
    )


# --------------------------------------------------------------------------- cameras
def project(points_world: np.ndarray, K: np.ndarray, w2c: np.ndarray, width: int, height: int, near: float = 0.1):
    """Returns (uv [N,2], depth [N], valid [N])."""
    pc = transform_points(w2c, points_world)
    z = pc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    uv = (pc[:, :2] / safe_z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    valid = (z > near) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, z, valid


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV-convention camera-to-world matrix looking from eye to target."""
    eye, target, up = map(lambda a: np.asarray(a, dtype=float), (eye, target, up))
    fwd = normalize(target - eye)
    right = normalize(np.cross(fwd, up))
    down = np.cross(fwd, right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, fwd, eye
    return c2w


def intrinsics_from_fov(width: int, height: int, fov_x_deg: float) -> np.ndarray:
    fx = 0.5 * width / np.tan(np.deg2rad(fov_x_deg) / 2)
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])


# --------------------------------------------------------------------------- trajectories
def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding (keeps length)."""
    x = np.asarray(x, dtype=float)
    if window <= 1 or len(x) < 2:
        return x.copy()
    window = int(window) | 1  # force odd
    pad = window // 2
    pad_width = [(pad, pad)] + [(0, 0)] * (x.ndim - 1)
    xp = np.pad(x, pad_width, mode="edge")
    kernel = np.ones(window) / window
    if x.ndim == 1:
        return np.convolve(xp, kernel, mode="valid")
    return np.stack([np.convolve(xp[:, i], kernel, mode="valid") for i in range(x.shape[1])], 1)


def smooth_angles(yaws: np.ndarray, window: int) -> np.ndarray:
    return smooth(np.unwrap(np.asarray(yaws, dtype=float)), window)


def interp_track(t_src, pos_src, yaw_src, t_dst):
    """Linear position + unwrapped-yaw interpolation. Returns (pos, yaw, inside)
    where ``inside`` marks t_dst samples within the source time span."""
    t_src = np.asarray(t_src, dtype=float)
    pos_src = np.asarray(pos_src, dtype=float)
    yaw_u = np.unwrap(np.asarray(yaw_src, dtype=float))
    t_dst = np.asarray(t_dst, dtype=float)
    if len(t_src) == 1:
        pos = np.repeat(pos_src, len(t_dst), 0)
        yaw = np.full(len(t_dst), yaw_u[0])
        inside = np.abs(t_dst - t_src[0]) < 1e-6
        return pos, yaw, inside
    pos = np.stack([np.interp(t_dst, t_src, pos_src[:, i]) for i in range(3)], 1)
    yaw = np.interp(t_dst, t_src, yaw_u)
    inside = (t_dst >= t_src[0] - 1e-6) & (t_dst <= t_src[-1] + 1e-6)
    return pos, yaw, inside


def chase_camera_poses(
    ego_pos: np.ndarray,
    ego_yaw: np.ndarray,
    distance: float = 8.0,
    height: float = 3.0,
    lookahead: float = 6.0,
    target_height: float = 1.0,
    smooth_window: int = 15,
) -> np.ndarray:
    """Third-person camera trailing the ego car. Returns (N,4,4) c2w."""
    yaw_s = smooth_angles(ego_yaw, smooth_window)
    pos_s = smooth(ego_pos, smooth_window)
    fwd = np.stack([np.cos(yaw_s), np.sin(yaw_s), np.zeros_like(yaw_s)], 1)
    up = np.array([0.0, 0.0, 1.0])
    eyes = pos_s - fwd * distance + up * height
    targets = pos_s + fwd * lookahead + up * target_height
    return np.stack([look_at(e, t) for e, t in zip(eyes, targets)])


# --------------------------------------------------------------------------- quaternions
def quat_from_z_to(normals: np.ndarray) -> np.ndarray:
    """(w,x,y,z) quaternions rotating +z onto each unit normal."""
    n = normalize(np.asarray(normals, dtype=float))
    q = np.stack([1.0 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))], 1)
    degenerate = n[:, 2] < -1.0 + 1e-6
    q[degenerate] = np.array([0.0, 1.0, 0.0, 0.0])
    return normalize(q)


def quat_from_yaw(yaw) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=float)
    return np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], -1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize(np.asarray(q, dtype=float))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# --------------------------------------------------------------------------- point clouds
def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float):
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx], colors[idx]


def sky_dome(center, radius: float, n: int, rng: np.random.Generator, color=(205, 220, 238)):
    """Points on the upper hemisphere (elevation 2..80 deg) to give sky Gaussians a home."""
    az = rng.uniform(0, 2 * np.pi, n)
    el = np.deg2rad(rng.uniform(2, 80, n))
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    pts = np.asarray(center) + d * radius
    cols = np.tile(np.asarray(color, dtype=np.uint8), (n, 1))
    return pts, cols
