import numpy as np
import pytest

from conveyor_counter.dedup import dhash, hamming_matrix, iou, same_annotations
from conveyor_counter.prepare_dataset import parse_label_line, parse_position


def test_iou_basic_cases() -> None:
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1.0)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert iou((0, 0, 2, 1), (1, 0, 3, 1)) == pytest.approx(1 / 3)


def test_same_annotations_matches_shifted_boxes_in_any_order() -> None:
    a = [[0.2, 0.2, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]]
    b = [[0.701, 0.7, 0.2, 0.2], [0.2, 0.201, 0.2, 0.2]]
    assert same_annotations(a, b)


def test_same_annotations_rejects_moved_box_or_different_count() -> None:
    a = [[0.2, 0.2, 0.2, 0.2]]
    assert not same_annotations(a, [[0.5, 0.5, 0.2, 0.2]])
    assert not same_annotations(a, a + a)


def test_dhash_is_stable_under_resize_and_detects_change() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((80, 90)) * 255).astype(np.uint8)
    img = np.repeat(np.repeat(img, 4, axis=0), 4, axis=1)  # blocky so resizing is gentle
    import cv2

    h = np.array([dhash(img), dhash(cv2.resize(img, (180, 160))), dhash(255 - img)])
    d = hamming_matrix(h)
    assert d[0, 1] <= 4  # resized copy: almost identical
    assert d[0, 2] >= 40  # inverted image: very different


def test_parse_label_line_box_and_polygon() -> None:
    assert parse_label_line("3 0.5 0.5 0.2 0.4") == [0.5, 0.5, 0.2, 0.4]
    cx, cy, w, h = parse_label_line("1 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6")
    assert (cx, cy, w, h) == pytest.approx((0.3, 0.4, 0.4, 0.4))
    assert parse_label_line("") is None
    with pytest.raises(ValueError):
        parse_label_line("1 0.1 0.2")


def test_parse_position_from_file_names() -> None:
    assert parse_position("frame_00466_jpg.rf.abc.jpg") == ("cam_a", 466)
    assert parse_position("Screenshot-from-2025-08-13-18-22-45_png.rf.x.jpg") == (
        "cam_b",
        18 * 3600 + 22 * 60 + 45,
    )
    with pytest.raises(ValueError):
        parse_position("random.jpg")


def test_read_boxes_drops_tiny_annotation_slips(tmp_path) -> None:
    from conveyor_counter.prepare_dataset import read_boxes

    label = tmp_path / "x.txt"
    label.write_text("0 0.5 0.5 0.3 0.3\n0 0.37 0.05 0.0009 0.02\n")
    boxes, dropped = read_boxes(label, min_side=0.005)
    assert boxes == [[0.5, 0.5, 0.3, 0.3]] and dropped == 1
