"""Stage 1: Waymo Open Dataset (Perception v1.4.x TFRecord) -> training-ready scene folder.

Run inside the `chasecam-waymo` env (TensorFlow + waymo-open-dataset, Linux only):

    python -m chasecam.extract --tfrecord segment-XXXX.tfrecord --out data/scene

Writes
    images/{frame:04d}_{CAM}.jpg     undistorted, downscaled RGB
    masks/{frame:04d}_{CAM}.png      255 where a moving object is (excluded from the splat loss)
    depth/{frame:04d}_{CAM}.npy      sparse LiDAR depth, float32 [N,3] = (u, v, depth)
    points.npz                       initial point cloud (xyz, rgb) with moving objects removed
    meta.json                        cameras, poses, timestamps
    tracks.json                      3D tracked boxes in world frame + dynamic flag
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .config import add_config_args, load_config
from .geometry import (
    CV_TO_WAYMO_CAM,
    box_surface_points,
    points_in_box,
    project,
    sky_dome,
    transform_points,
    voxel_downsample,
    yaw_of,
)


def _waymo_imports():
    import tensorflow as tf  # noqa: F401  (needed by frame_utils)

    try:
        tf.config.set_visible_devices([], "GPU")  # keep TF off the GPU; torch needs it later
    except Exception:
        pass
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.utils import frame_utils

    return tf, dataset_pb2, frame_utils


def iter_frames(path: str):
    tf, dataset_pb2, _ = _waymo_imports()
    for data in tf.data.TFRecordDataset(path, compression_type=""):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(bytearray(data.numpy()))
        yield frame


def _mat(transform) -> np.ndarray:
    return np.array(transform, dtype=np.float64).reshape(4, 4)


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--tfrecord", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = load_config(args.config, args.set).extract

    tf, dataset_pb2, frame_utils = _waymo_imports()
    CamName = dataset_pb2.CameraName.Name
    LabelType = dataset_pb2.Label.Type if hasattr(dataset_pb2, "Label") else None
    if LabelType is None:
        from waymo_open_dataset import label_pb2

        LabelType = label_pb2.Label.Type

    out = Path(args.out)
    for d in ("images", "masks", "depth"):
        (out / d).mkdir(parents=True, exist_ok=True)

    wanted = list(cfg.cameras)
    s = float(cfg.downscale)
    rng = np.random.default_rng(0)

    T0_inv = None
    calibs = {}
    frames_meta = []
    tracks: dict[str, dict] = {}
    labels_per_frame: list[list[dict]] = []
    lidar_world_per_frame: list[np.ndarray] = []  # only for frames used in the init cloud
    lidar_rgb_per_frame: list[np.ndarray] = []
    lidar_frame_ids: list[int] = []
    pending_depth = []  # (frame_idx, cam, K, w2c, W, H) -> filled after we have points
    ground_z = None
    context_info = {}

    for fi, frame in enumerate(tqdm(iter_frames(args.tfrecord), desc="frames")):
        if cfg.max_frames and fi >= cfg.max_frames:
            break
        pose_global = _mat(frame.pose.transform)
        if T0_inv is None:
            T0_inv = np.linalg.inv(pose_global)
            st = frame.context.stats
            context_info = {
                "segment": frame.context.name,
                "location": st.location,
                "time_of_day": st.time_of_day,
                "weather": st.weather,
            }
            for c in frame.context.camera_calibrations:
                name = CamName.Name(c.name)
                fu, fv, cu, cv_, k1, k2, p1, p2, k3 = list(c.intrinsic)[:9]
                K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1.0]])
                calibs[name] = dict(
                    K=K,
                    dist=np.array([k1, k2, p1, p2, k3]),
                    extrinsic=_mat(c.extrinsic.transform),  # vehicle <- camera (Waymo cam axes)
                    W=int(c.width),
                    H=int(c.height),
                )
        ego_world = T0_inv @ pose_global

        # ---------------------------------------------------------------- labels
        frame_labels = []
        for lab in frame.laser_labels:
            b = lab.box
            c_world = transform_points(ego_world, np.array([[b.center_x, b.center_y, b.center_z]]))[0]
            yaw = b.heading + yaw_of(ego_world[:3, :3])
            speed = float(np.hypot(lab.metadata.speed_x, lab.metadata.speed_y))
            typ = LabelType.Name(lab.type)
            rec = dict(id=lab.id, type=typ, center=c_world.tolist(), yaw=float(yaw), speed=speed,
                       dims=[b.length, b.width, b.height])
            frame_labels.append(rec)
            tr = tracks.setdefault(lab.id, dict(id=lab.id, type=typ, dims=[], frames=[]))
            tr["dims"].append([b.length, b.width, b.height])
            tr["frames"].append(dict(frame=fi, center=c_world.tolist(), yaw=float(yaw), speed=speed))
        labels_per_frame.append(frame_labels)

        # ---------------------------------------------------------------- images
        raw_images = {}
        cam_entries = []
        for im in frame.images:
            name = CamName.Name(im.name)
            bgr = cv2.imdecode(np.frombuffer(im.image, np.uint8), cv2.IMREAD_COLOR)
            raw_images[name] = bgr
            if name not in wanted:
                continue
            cal = calibs[name]
            und = cv2.undistort(bgr, cal["K"], cal["dist"])
            W, H = int(round(cal["W"] / s)), int(round(cal["H"] / s))
            und = cv2.resize(und, (W, H), interpolation=cv2.INTER_AREA)
            K = cal["K"].copy()
            K[0, :] *= W / cal["W"]
            K[1, :] *= H / cal["H"]
            # Per-image pose (accounts for capture time) if present, else frame pose.
            pose_img = _mat(im.pose.transform) if len(im.pose.transform) == 16 else pose_global
            c2w = T0_inv @ pose_img @ cal["extrinsic"] @ CV_TO_WAYMO_CAM
            stem = f"{fi:04d}_{name}"
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), und, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cam_entries.append(dict(camera=name, file=f"images/{stem}.jpg", mask=f"masks/{stem}.png",
                                    depth=f"depth/{stem}.npy", K=K.tolist(), c2w=c2w.tolist(), W=W, H=H))
            pending_depth.append((fi, stem, K, np.linalg.inv(c2w), W, H))

        frames_meta.append(dict(index=fi, timestamp=frame.timestamp_micros * 1e-6,
                                ego_pose=ego_world.tolist(), cameras=cam_entries))

        # ---------------------------------------------------------------- lidar
        range_images, camera_projections, _, range_image_top_pose = frame_utils.parse_range_image_and_camera_projection(frame)
        pts_list, cp_list = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose)
        pts_v = np.concatenate(pts_list, 0).astype(np.float64)  # vehicle frame
        cp = np.concatenate(cp_list, 0)
        if ground_z is None:
            r = np.linalg.norm(pts_v[:, :2], axis=1)
            ring = pts_v[(r > 3) & (r < 15) & (np.abs(pts_v[:, 1]) < 6)]
            zs = np.sort(ring[:, 2])
            ground_z = float(np.median(zs[: max(1, len(zs) // 5)])) if len(zs) else -0.3
        pts_w = transform_points(ego_world, pts_v)

        # Per-image sparse depth from this sweep (rolling shutter ignored; fine at 10 Hz).
        for (pfi, stem, K, w2c, W, H) in [d for d in pending_depth if d[0] == fi]:
            uv, z, ok = project(pts_w, K, w2c, W, H)
            np.save(out / "depth" / f"{stem}.npy", np.concatenate([uv[ok], z[ok, None]], 1).astype(np.float32))

        if fi % max(1, int(cfg.lidar_every)) == 0:
            # Colour points from the camera they project into (cp[:,0] = camera id, 1:3 = pixel).
            rgb = np.full((len(pts_w), 3), 128, np.uint8)
            has = np.zeros(len(pts_w), bool)
            for cam_id in np.unique(cp[:, 0]):
                if cam_id == 0:
                    continue
                name = CamName.Name(int(cam_id))
                img = raw_images.get(name)
                if img is None:
                    continue
                sel = cp[:, 0] == cam_id
                x = np.clip(cp[sel, 1].astype(int), 0, img.shape[1] - 1)
                y = np.clip(cp[sel, 2].astype(int), 0, img.shape[0] - 1)
                rgb[sel] = img[y, x, ::-1]
                has |= sel
            lidar_world_per_frame.append(pts_w[has])
            lidar_rgb_per_frame.append(rgb[has])
            lidar_frame_ids.append(fi)

    n_frames = len(frames_meta)
    print(f"Read {n_frames} frames from {context_info.get('segment')} ({context_info.get('location')}, "
          f"{context_info.get('time_of_day')}, {context_info.get('weather')})")

    # ---------------------------------------------------------------- dynamic tracks
    for tr in tracks.values():
        centers = np.array([f["center"] for f in tr["frames"]])
        disp = float(np.linalg.norm(centers.max(0)[:2] - centers.min(0)[:2])) if len(centers) > 1 else 0.0
        vmax = max(f["speed"] for f in tr["frames"])
        tr["dims"] = np.median(np.array(tr["dims"]), 0).tolist()
        tr["displacement"] = disp
        tr["dynamic"] = bool(
            tr["type"] in cfg.always_dynamic_types
            or (tr["type"] == "TYPE_VEHICLE" and (disp > cfg.dynamic_min_displacement or vmax > cfg.dynamic_min_speed))
        )
    dynamic_ids = {k for k, v in tracks.items() if v["dynamic"]}
    print(f"{len(tracks)} tracks, {len(dynamic_ids)} dynamic "
          f"({sum(tracks[k]['type'] == 'TYPE_VEHICLE' for k in dynamic_ids)} vehicles)")

    # ---------------------------------------------------------------- masks
    margin = float(cfg.mask_box_margin)
    kernel = np.ones((cfg.mask_dilate_px * 2 + 1,) * 2, np.uint8) if cfg.mask_dilate_px > 0 else None
    for fm in tqdm(frames_meta, desc="masks"):
        labs = [l for l in labels_per_frame[fm["index"]] if l["id"] in dynamic_ids]
        for cam in fm["cameras"]:
            K, w2c = np.array(cam["K"]), np.linalg.inv(np.array(cam["c2w"]))
            mask = np.zeros((cam["H"], cam["W"]), np.uint8)
            for l in labs:
                dims = np.array(l["dims"]) + 2 * margin
                surf = box_surface_points(l["center"], dims, l["yaw"], n_per_edge=10)
                uv, z, _ = project(surf, K, w2c, cam["W"], cam["H"])
                front = z > 0.1
                if front.sum() < 3:
                    continue
                pts2d = np.clip(uv[front], -4 * cam["W"], 5 * cam["W"]).astype(np.int32)
                cv2.fillConvexPoly(mask, cv2.convexHull(pts2d), 255)
            if kernel is not None:
                mask = cv2.dilate(mask, kernel)
            cv2.imwrite(str(out / cam["mask"]), mask)

    # ---------------------------------------------------------------- init point cloud
    keep_pts, keep_rgb = [], []
    for fi, pts, rgb in zip(lidar_frame_ids, lidar_world_per_frame, lidar_rgb_per_frame):
        bad = np.zeros(len(pts), bool)
        for l in labels_per_frame[fi]:
            if l["id"] in dynamic_ids:
                bad |= points_in_box(pts, l["center"], l["dims"], l["yaw"], margin=0.3)
        keep_pts.append(pts[~bad])
        keep_rgb.append(rgb[~bad])
    pts = np.concatenate(keep_pts)
    rgb = np.concatenate(keep_rgb)
    pts, rgb = voxel_downsample(pts, rgb, float(cfg.voxel_size))
    if len(pts) > cfg.max_init_points:
        sel = rng.choice(len(pts), cfg.max_init_points, replace=False)
        pts, rgb = pts[sel], rgb[sel]
    cam_centers = np.array([c["c2w"] for f in frames_meta for c in f["cameras"]])[:, :3, 3]
    extent = float(np.linalg.norm(cam_centers - cam_centers.mean(0), axis=1).max())
    radius = max(200.0, 3.0 * extent)
    sky_p, sky_c = sky_dome(cam_centers.mean(0), radius, int(cfg.sky_points), rng)
    np.savez_compressed(out / "points.npz", xyz=np.concatenate([pts, sky_p]).astype(np.float32),
                        rgb=np.concatenate([rgb, sky_c]).astype(np.uint8))
    print(f"Init cloud: {len(pts):,} LiDAR points + {len(sky_p):,} sky points")

    meta = dict(context=context_info, ground_z=ground_z, cameras=wanted, frames=frames_meta,
                camera_extent=extent, sky_radius=radius)
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "tracks.json").write_text(json.dumps(list(tracks.values())))
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
