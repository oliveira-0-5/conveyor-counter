import cv2
import numpy as np
import supervision as sv

from conveyor_counter.classes import CLASS_ID
from conveyor_counter.error_analysis import match
from conveyor_counter.evaluate import ci, coco_as_boxes, load_split


def _write_split(root, label_text: str | None, classes: str | None = None) -> None:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    cv2.imwrite(str(root / "images" / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    if label_text is not None:
        (root / "labels" / "a.txt").write_text(label_text)
    if classes is not None:
        (root / "classes.txt").write_text(classes)


def test_load_split_converts_to_pixels(tmp_path) -> None:
    _write_split(tmp_path, "0 0.5 0.5 0.5 0.2\n")
    (s,) = load_split(tmp_path)
    assert s.target.class_id.tolist() == [0]
    assert np.allclose(s.target.xyxy, [[50, 40, 150, 60]])


def test_load_split_remaps_label_studio_class_order(tmp_path) -> None:
    # Label Studio exported classes in another order: id 0 there is "bag"
    _write_split(tmp_path, "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n", classes="bag\nbox\n")
    (s,) = load_split(tmp_path)
    assert s.target.class_id.tolist() == [CLASS_ID["bag"], CLASS_ID["box"]]


def test_image_without_label_file_is_a_negative(tmp_path) -> None:
    _write_split(tmp_path, None)
    (s,) = load_split(tmp_path)
    assert len(s.target) == 0 and s.target.xyxy.shape == (0, 4)


def test_coco_baseline_drops_people_and_relabels_as_box() -> None:
    names = {0: "person", 28: "suitcase"}
    det = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [5, 5, 20, 20]], float),
        class_id=np.array([0, 28]),
        confidence=np.array([0.9, 0.5]),
    )
    out = coco_as_boxes(det, names)
    assert len(out) == 1 and out.class_id.tolist() == [0]


def test_match_is_class_aware_and_one_to_one() -> None:
    target = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], float), class_id=np.array([0]))
    pred = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], float),
        class_id=np.array([1, 0, 0]),  # wrong class, right class, nothing there
        confidence=np.array([0.9, 0.8, 0.7]),
    )
    tp, fp, fn = match(pred, target)
    assert tp == [1] and sorted(fp) == [0, 2] and fn == []


def test_ci_percentiles() -> None:
    lo, hi = ci(np.arange(1001, dtype=float))
    assert (lo, hi) == (25.0, 975.0)
