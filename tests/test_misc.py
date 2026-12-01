import pytest

pytest.importorskip("PIL")

from chasecam.config import load_config  # noqa: E402
from chasecam.enhance_seedvr2 import chunk_ranges  # noqa: E402


def test_config_overrides():
    cfg = load_config(overrides=["train.max_steps=123", "render.chase.distance=4.5", "extract.cameras=[FRONT]"])
    assert cfg.train.max_steps == 123
    assert cfg.render.chase["distance"] == 4.5
    assert cfg.extract.cameras == ["FRONT"]
    assert cfg.seedvr2.chunk_frames % 4 == 1 and cfg.seedvr2.batch_size % 4 == 1


@pytest.mark.parametrize("n,size,ov", [(600, 61, 8), (61, 61, 8), (30, 61, 8), (200, 41, 4)])
def test_chunk_ranges_cover_everything(n, size, ov):
    r = chunk_ranges(n, size, ov)
    covered = set()
    for s, e in r:
        assert 0 <= s < e <= n and e - s <= size
        covered |= set(range(s, e))
    assert covered == set(range(n))
    for (s0, e0), (s1, e1) in zip(r, r[1:]):
        assert s1 < e0  # consecutive chunks overlap
