"""Counting rules on hand-made trajectories (no video, no model).

Vertical line x = 100 from (100, 0) to (100, 200); objects move left to right, so the
downstream point is (150, 100).
"""

import pytest

from conveyor_counter.counting import LineCounter, direction_towards, side_of_line

LINE = ((100.0, 0.0), (100.0, 200.0), (150.0, 100.0))  # start, end, downstream


def run(counter: LineCounter, tracks: dict[int, list[float]], cls: str = "box", y: float = 100):
    """Feed x positions frame by frame; each track has one x per frame (None = not seen)."""
    n = max(len(xs) for xs in tracks.values())
    for f in range(n):
        obs = [
            (tid, (xs[f], y), cls)
            for tid, xs in tracks.items()
            if f < len(xs) and xs[f] is not None
        ]
        counter.update(f, f / 30, obs)
    return counter


def test_points_on_opposite_sides_have_opposite_signs() -> None:
    a, b = LINE[0], LINE[1]
    assert side_of_line((150, 100), a, b) * side_of_line((50, 100), a, b) < 0
    assert side_of_line((100, 50), a, b) == 0
    assert direction_towards((150, 100), a, b) == -direction_towards((50, 100), a, b)


def test_simple_crossing_counts_once() -> None:
    c = run(LineCounter(*LINE), {1: [80, 90, 95, 105, 110, 120, 130]})
    assert c.count == 1 and c.events[0].track_id == 1


def test_wrong_direction_is_not_counted() -> None:
    c = run(LineCounter(*LINE), {1: [130, 120, 110, 95, 90, 80]})
    assert c.count == 0


def test_back_and_forth_counts_once() -> None:
    xs = [80, 90, 110, 120, 130, 90, 80, 70, 110, 120, 130, 140]
    c = run(LineCounter(*LINE), {1: xs})
    assert c.count == 1


def test_stopped_on_line_with_jitter_does_not_count_twice() -> None:
    xs = [80, 90, 110, 115, 120] + [101, 99, 101, 99, 101] * 4 + [120, 130]
    c = run(LineCounter(*LINE, min_frames=3), {1: xs})
    assert c.count == 1


def test_jitter_without_real_crossing_is_ignored() -> None:
    xs = [90, 95] + [99, 101, 99, 101, 99, 101] + [95, 90]  # never 3 frames past the line
    c = run(LineCounter(*LINE, min_frames=3), {1: xs})
    assert c.count == 0


def test_two_touching_boxes_with_distinct_ids_count_two() -> None:
    c = run(LineCounter(*LINE), {1: [85, 95, 105, 115, 125], 2: [75, 85, 95, 105, 115, 125]})
    assert c.count == 2


def test_short_occlusion_same_id_counts_once() -> None:
    xs = [80, 90, None, None, 110, 120, 130]  # hidden for 2 frames while crossing
    c = run(LineCounter(*LINE), {1: xs})
    assert c.count == 1


def test_only_selected_classes_are_counted() -> None:
    c = LineCounter(*LINE, count_classes={"box"})
    run(c, {1: [80, 90, 110, 120, 130]}, cls="bag")
    assert c.count == 0


def test_class_is_majority_vote_not_last_frame() -> None:
    c = LineCounter(*LINE, count_classes={"box"})
    labels = ["box", "box", "box", "bag", "bag", "bag", "box"]
    xs = [70, 80, 90, 110, 120, 130, 140]
    for f, (x, lab) in enumerate(zip(xs, labels, strict=True)):
        c.update(f, f / 30, [(1, (x, 100), lab)])
    assert c.count == 1 and c.events[0].class_name == "box"


def test_crossing_outside_segment_is_ignored() -> None:
    c = run(LineCounter(*LINE), {1: [80, 90, 110, 120, 130]}, y=500)  # below the segment
    assert c.count == 0


def test_downstream_point_on_line_raises() -> None:
    with pytest.raises(ValueError):
        LineCounter(LINE[0], LINE[1], downstream=(100.0, 50.0))
