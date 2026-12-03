import numpy as np
import pytest

from conveyor_counter.dedup import iou
from conveyor_counter.synthetic import (
    cutout_from_mask,
    find_free_spot,
    match_brightness,
    paste,
    polygon_mask,
    resize_cutout,
)


def _disc_cutout(size: int = 21) -> np.ndarray:
    """White disc on a transparent square: opaque only inside the circle."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]
    mask = ((yy - size // 2) ** 2 + (xx - size // 2) ** 2 <= (size // 3) ** 2).astype(np.uint8)
    return cutout_from_mask(img, mask * 255)


def test_cutout_from_mask_crops_to_mask_and_sets_alpha() -> None:
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:8] = 255
    rgba = cutout_from_mask(img, mask)
    assert rgba.shape == (3, 5, 4)
    assert (rgba[..., 3] == 255).all()


def test_polygon_mask_fills_square() -> None:
    mask = polygon_mask([np.array([[2, 2], [7, 2], [7, 7], [2, 7]])], 10, 10)
    assert mask[4, 4] == 255 and mask[0, 0] == 0


def test_paste_returns_tight_box_and_changes_only_near_object() -> None:
    bg = np.zeros((100, 100, 3), dtype=np.uint8)
    rgba = _disc_cutout()
    out, box = paste(bg, rgba, x=40, y=30, shadow=False)
    ys, xs = np.where(rgba[..., 3] > 0)
    assert box == (40 + xs.min(), 30 + ys.min(), 40 + xs.max() + 1, 30 + ys.max() + 1)
    assert out[30 + 10, 40 + 10].sum() > 0  # centre of the disc is painted
    assert out[:25].sum() == 0  # far away: untouched


def test_paste_rejects_out_of_bounds() -> None:
    with pytest.raises(ValueError):
        paste(np.zeros((20, 20, 3), np.uint8), _disc_cutout(), x=10, y=10)


def test_shadow_darkens_background_below_object() -> None:
    bg = np.full((100, 100, 3), 200, dtype=np.uint8)
    rgba = _disc_cutout()
    h, w = rgba.shape[:2]
    out, _ = paste(bg, rgba, x=40, y=30, shadow=True)
    assert out[30 + h + 1, 40 + w // 2].mean() < 200  # just below the disc


def test_resize_keeps_aspect_ratio() -> None:
    rgba = np.zeros((20, 40, 4), dtype=np.uint8)
    assert resize_cutout(rgba, 10).shape[:2] == (10, 20)


def test_match_brightness_moves_towards_reference() -> None:
    rgba = np.full((5, 5, 4), 200, dtype=np.uint8)
    dark = np.full((5, 5, 3), 50, dtype=np.uint8)
    out = match_brightness(rgba, dark, strength=0.5)
    assert 50 < out[..., 0].mean() < 200


def test_find_free_spot_avoids_occupied_and_respects_band() -> None:
    rng = np.random.default_rng(0)
    occupied = [(0.0, 0.0, 50.0, 100.0)]  # left half taken
    for _ in range(20):
        spot = find_free_spot((100, 100), (20, 20), occupied, rng, y_range=(40, 60))
        assert spot is not None
        x, y = spot
        assert iou((x, y, x + 20, y + 20), occupied[0]) <= 0.05
        assert 40 <= y <= 60


def test_find_free_spot_gives_up_when_full() -> None:
    rng = np.random.default_rng(0)
    assert find_free_spot((50, 50), (20, 20), [(0, 0, 50, 50)], rng, attempts=10) is None


def test_paste_at_bottom_right_edge_with_shadow() -> None:
    bg = np.full((60, 60, 3), 100, dtype=np.uint8)
    rgba = _disc_cutout()
    h, w = rgba.shape[:2]
    out, box = paste(bg, rgba, x=60 - w, y=60 - h, shadow=True)  # shadow fully clipped
    assert out.shape == bg.shape and box[2] <= 60 and box[3] <= 60
