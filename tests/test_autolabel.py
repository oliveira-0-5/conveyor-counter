from conveyor_counter.autolabel import filter_detections, map_phrase
from conveyor_counter.classes import CLASS_ID


def test_map_phrase_single_and_ambiguous() -> None:
    assert map_phrase("cardboard box") == "box"
    assert map_phrase("plastic bag") == "bag"
    assert map_phrase("Suitcase") == "bag"
    assert map_phrase("box") == "box"  # single-word fallback
    assert map_phrase("cardboard box plastic bag") is None  # merged phrase: ambiguous
    assert map_phrase("table") is None
    assert map_phrase("bottle") is None  # not prompted (no bottles in domain videos)


def test_filters_score_size_and_area() -> None:
    boxes = [(10, 10, 60, 60), (0, 0, 95, 95), (10, 10, 15, 60), (70, 70, 90, 90)]
    out = filter_detections(boxes, [0.9, 0.9, 0.9, 0.2], ["box", "box", "box", "bag"], 100, 100)
    # kept only the first: 2nd covers > 50 % of the frame, 3rd too thin, 4th low score
    assert out == [(CLASS_ID["box"], (10, 10, 60, 60))]


def test_class_agnostic_nms_keeps_higher_score() -> None:
    boxes = [(10, 10, 60, 60), (12, 12, 61, 61)]
    out = filter_detections(boxes, [0.5, 0.8], ["box", "bag"], 200, 200)
    assert out == [(CLASS_ID["bag"], (12, 12, 61, 61))]
