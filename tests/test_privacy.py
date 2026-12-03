import numpy as np

from conveyor_counter.privacy import blur_boxes


def _checkerboard(h: int = 100, w: int = 100) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    board = (((yy // 2) + (xx // 2)) % 2 * 255).astype(np.uint8)
    return np.dstack([board] * 3)


def test_blur_removes_detail_inside_box_only() -> None:
    img = _checkerboard()
    out = blur_boxes(img, [(40, 40, 60, 60)], pad=0.0)
    assert out[42:58, 42:58].std() < 0.3 * img[42:58, 42:58].std()  # fine detail gone
    assert np.array_equal(out[:30], img[:30])  # far from the box: untouched
    assert np.array_equal(img, _checkerboard())  # input not modified


def test_padding_grows_the_blurred_area() -> None:
    img = _checkerboard()
    out = blur_boxes(img, [(40, 40, 60, 60)], pad=0.25)  # 5 px per side
    assert not np.array_equal(out[36:39, 45:55], img[36:39, 45:55])


def test_boxes_at_border_and_degenerate_boxes_are_safe() -> None:
    img = _checkerboard()
    out = blur_boxes(img, [(-10, -10, 20, 20), (90, 90, 120, 120), (50, 50, 50.5, 80)])
    assert out.shape == img.shape
