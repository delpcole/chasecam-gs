import numpy as np
import pytest

from chasecam import geometry as g


def test_cv_to_waymo_axes():
    M = g.CV_TO_WAYMO_CAM[:3, :3]
    np.testing.assert_allclose(M @ [0, 0, 1], [1, 0, 0])   # cv forward -> waymo forward (+x)
    np.testing.assert_allclose(M @ [1, 0, 0], [0, -1, 0])  # cv right   -> waymo right (-y)
    np.testing.assert_allclose(M @ [0, 1, 0], [0, 0, -1])  # cv down    -> waymo down (-z)
    assert np.isclose(np.linalg.det(M), 1.0)


def test_look_at_projects_target_to_center():
    c2w = g.look_at([0, 0, 2], [10, 0, 2])
    K = g.intrinsics_from_fov(640, 360, 60)
    uv, z, ok = g.project(np.array([[10.0, 0, 2]]), K, np.linalg.inv(c2w), 640, 360)
    assert ok[0]
    np.testing.assert_allclose(uv[0], [320, 180], atol=1e-6)
    np.testing.assert_allclose(z[0], 10.0)
    # a point to the left (+y in world) must land on the left half of the image
    uv, _, _ = g.project(np.array([[10.0, 2, 2]]), K, np.linalg.inv(c2w), 640, 360)
    assert uv[0, 0] < 320
    # a point above must land in the upper half
    uv, _, _ = g.project(np.array([[10.0, 0, 4]]), K, np.linalg.inv(c2w), 640, 360)
    assert uv[0, 1] < 180


def test_waymo_style_camera_chain_matches_look_at():
    # A Waymo front camera: camera axes == vehicle axes, 1.5 m up. Through CV_TO_WAYMO_CAM it must
    # be equivalent to an OpenCV camera looking along +x.
    ext = np.eye(4)
    ext[2, 3] = 1.5
    c2w = ext @ g.CV_TO_WAYMO_CAM
    ref = g.look_at([0, 0, 1.5], [1, 0, 1.5])
    np.testing.assert_allclose(c2w, ref, atol=1e-9)


def test_behind_camera_invalid():
    c2w = g.look_at([0, 0, 0], [1, 0, 0])
    K = g.intrinsics_from_fov(100, 100, 90)
    _, _, ok = g.project(np.array([[-5.0, 0, 0]]), K, np.linalg.inv(c2w), 100, 100)
    assert not ok[0]


def test_box_corners_and_inside():
    c, dims, yaw = np.array([5.0, 2.0, 1.0]), (4.0, 2.0, 1.5), np.pi / 2
    corners = g.box_corners(c, dims, yaw)
    # rotated 90deg: length now along y
    np.testing.assert_allclose(corners[:, 1].max() - corners[:, 1].min(), 4.0)
    np.testing.assert_allclose(corners[:, 0].max() - corners[:, 0].min(), 2.0)
    pts = np.array([[5.0, 3.9, 1.0], [6.5, 2.0, 1.0], [5, 2, 1.0 - 0.75 + 0.05]])
    inside = g.points_in_box(pts, c, dims, yaw)
    assert inside.tolist() == [True, False, True]
    # bottom clearance keeps road points
    assert not g.points_in_box(pts[2:], c, dims, yaw, bottom_clearance=0.2)[0]


def test_box_surface_points_on_surface():
    pts = g.box_surface_points([0, 0, 0], (4, 2, 1), 0.3, n_per_edge=5)
    local = pts @ g.rot_z(0.3)
    on_face = (np.isclose(np.abs(local[:, 0]), 2) | np.isclose(np.abs(local[:, 1]), 1)
               | np.isclose(np.abs(local[:, 2]), 0.5))
    assert on_face.all()


def test_smooth_keeps_length_and_constant():
    x = np.ones((20, 3))
    np.testing.assert_allclose(g.smooth(x, 7), x)
    assert g.smooth(np.arange(10.0), 4).shape == (10,)


def test_smooth_angles_across_wrap():
    yaws = np.array([3.1, 3.13, -3.13, -3.1])  # crosses +/-pi
    s = g.smooth_angles(yaws, 3)
    assert np.all(np.abs(np.diff(s)) < 0.1)


def test_interp_track():
    pos, yaw, inside = g.interp_track([0, 1], [[0, 0, 0], [10, 0, 0]], [3.1, -3.1], [0.5, 2.0])
    np.testing.assert_allclose(pos[0], [5, 0, 0])
    assert inside.tolist() == [True, False]
    assert abs(np.cos(yaw[0]) - np.cos(np.pi)) < 1e-3  # interpolates the short way round


def test_chase_camera_is_behind_and_above():
    n = 30
    pos = np.stack([np.linspace(0, 30, n), np.zeros(n), np.zeros(n)], 1)
    yaw = np.zeros(n)
    c2w = g.chase_camera_poses(pos, yaw, distance=8, height=3, lookahead=5, target_height=1, smooth_window=5)
    eye = c2w[10, :3, 3]
    np.testing.assert_allclose(eye, [pos[10, 0] - 8, 0, 3], atol=1e-6)
    # the car is visible: projects inside the frame, lower half
    K = g.intrinsics_from_fov(1024, 576, 70)
    uv, z, ok = g.project(pos[10:11] + [0, 0, 0.8], K, np.linalg.inv(c2w[10]), 1024, 576)
    assert ok[0] and uv[0, 1] > 288


@pytest.mark.parametrize("n", [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, -1], [0.3, -0.5, 0.8]])
def test_quat_from_z_to(n):
    n = np.asarray(n, float) / np.linalg.norm(n)
    q = g.quat_from_z_to(n[None])[0]
    np.testing.assert_allclose(g.quat_to_rotmat(q) @ [0, 0, 1], n, atol=1e-6)


def test_quat_yaw_composition():
    qz = g.quat_from_z_to(np.array([[1.0, 0, 0]]))[0]  # z -> x
    qy = g.quat_from_yaw(np.pi / 2)                   # then rotate 90deg about z
    q = g.quat_mul(qy, qz)
    np.testing.assert_allclose(g.quat_to_rotmat(q) @ [0, 0, 1], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(g.quat_to_rotmat(qy), g.rot_z(np.pi / 2), atol=1e-9)


def test_voxel_downsample_and_sky():
    pts = np.array([[0.01, 0, 0], [0.02, 0, 0], [1.0, 0, 0]])
    p, c = g.voxel_downsample(pts, np.zeros((3, 3), np.uint8), 0.5)
    assert len(p) == 2 and len(c) == 2
    sp, sc = g.sky_dome([0, 0, 0], 100, 500, np.random.default_rng(0))
    np.testing.assert_allclose(np.linalg.norm(sp, axis=1), 100)
    assert (sp[:, 2] > 0).all() and sc.shape == (500, 3)
