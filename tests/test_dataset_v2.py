import numpy as np

from conveyor_counter.prepare_dataset_v2 import temporal_split
from conveyor_counter.synthetic import recolour


def test_temporal_split_drops_boundary_frames():
    splits = [temporal_split(f, 0, 99, gap=5) for f in range(100)]
    assert splits[0] == "train" and splits[99] == "test"
    assert all(s == "" for s in splits[65:75])  # around the 70 % cut
    assert all(s == "" for s in splits[80:90])  # around the 85 % cut
    # order is never broken: train frames all precede val, val all precede test
    idx = {s: [i for i, x in enumerate(splits) if x == s] for s in ("train", "val", "test")}
    assert max(idx["train"]) < min(idx["val"]) and max(idx["val"]) < min(idx["test"])


def test_recolour_black_keeps_alpha_and_texture():
    rng = np.random.default_rng(0)
    rgba = np.zeros((40, 60, 4), np.uint8)
    rgba[..., :3] = (60, 120, 170)  # cardboard brown (BGR)
    rgba[..., :3] += rng.integers(0, 30, (40, 60, 1), dtype=np.uint8)  # texture
    rgba[..., 3] = 255
    rgba[:5, :5, 3] = 0
    out = recolour(rgba, "black")
    assert (out[..., 3] == rgba[..., 3]).all()
    assert out[..., :3].mean() < 70  # dark
    assert out[..., :3].std() > 1  # texture survives
    hsv_sat = out[..., :3].max(axis=-1).astype(int) - out[..., :3].min(axis=-1)
    assert hsv_sat.mean() < 15  # near grey, no longer brown
