import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from chasecam import vehicles as v  # noqa: E402
from chasecam.geometry import quat_to_rotmat  # noqa: E402


def test_axis_rotation_gltf():
    R = v.axis_rotation("+y", "+z")
    np.testing.assert_allclose(R @ [0, 0, 1], [1, 0, 0])  # forward -> +x
    np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1])  # up -> +z
    assert np.isclose(np.linalg.det(R), 1.0)
    with pytest.raises(ValueError):
        v.axis_rotation("+y", "-y")


def test_procedural_template_fits_box():
    dims = (4.5, 1.9, 1.5)
    t = v.build_template(dims, model=None, mesh_up="+y", mesh_forward="+z", color=(200, 0, 0),
                         points_per_m2=500, max_points=20000, shadow=True, sensor_dome=True)
    car = t.normals.any(1)
    ext = t.means[car].max(0) - t.means[car].min(0)
    np.testing.assert_allclose(ext, dims, rtol=0.05)
    assert np.allclose(np.linalg.norm(t.quats, axis=1), 1, atol=1e-5)
    # thin axis of each surfel follows the face normal
    i = int(np.flatnonzero(car)[0])
    np.testing.assert_allclose(quat_to_rotmat(t.quats[i]) @ [0, 0, 1], t.normals[i], atol=1e-5)
    # shadow sits at the bottom, under the car
    assert t.means[~car][:, 2].max() < -dims[2] / 2 + 0.1
    assert ((t.rgb >= 0) & (t.rgb <= 1)).all()


def test_mesh_file_roundtrip(tmp_path):
    # a box that is long along glTF +z (forward) must end up long along +x
    m = trimesh.creation.box(extents=[2.0, 1.5, 5.0])
    m.visual.face_colors = [0, 255, 0, 255]
    path = tmp_path / "car.glb"
    m.export(path)
    t = v.build_template((4.0, 2.0, 1.5), model=str(path), mesh_up="+y", mesh_forward="+z", color=(0, 0, 0),
                         points_per_m2=300, max_points=5000, shadow=False)
    ext = t.means.max(0) - t.means.min(0)
    np.testing.assert_allclose(ext, [4.0, 2.0, 1.5], rtol=0.05)
    assert t.rgb[:, 1].mean() > 0.8  # green survived


def test_pick_model_hash_stable(tmp_path):
    a = tmp_path / "a.glb"
    a.write_bytes(b"x")
    cfg = {"models": [str(a)], "truck_models": [], "truck_min_length": 6.5}
    assert v.pick_model("abc", 4.5, cfg) == str(a)
    assert v.pick_model("abc", 4.5, {"models": []}) is None
