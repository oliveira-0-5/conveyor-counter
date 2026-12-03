from conveyor_counter.auto_line import line_from_tracks
from conveyor_counter.counting import LineCounter


def moving_box(x0, y0, dx, dy, n=10, w=100, h=80):
    return [(x0 + k * dx, y0 + k * dy, x0 + k * dx + w, y0 + k * dy + h) for k in range(n)]


def test_right_to_left_gives_vertical_line_counting_leftwards():
    tracks = {1: moving_box(1000, 400, -40, 0), 2: moving_box(1100, 450, -35, 2)}
    auto = line_from_tracks(tracks, 1280, 720)
    assert auto is not None and auto.direction == "direita → esquerda"
    (x1, y1), (x2, y2) = auto.line.start, auto.line.end
    assert x1 == x2 and 0.2 * 1280 <= x1 <= 0.8 * 1280
    assert y1 < 400 and y2 > 530  # covers the band the boxes used
    assert auto.line.downstream[0] < x1
    # a box following the same path is counted once by the real counter
    c = LineCounter(auto.line.start, auto.line.end, auto.line.downstream)
    for f, (a, b, cc, d) in enumerate(moving_box(1000, 400, -20, 0, n=60)):
        c.update(f, f / 30, [(7, ((a + cc) / 2, (b + d) / 2), "box")])
    assert c.count == 1


def test_top_to_bottom_gives_horizontal_line():
    auto = line_from_tracks({1: moving_box(500, 50, 0, 30)}, 1280, 720)
    assert auto is not None and auto.direction == "cima → baixo"
    assert auto.line.start[1] == auto.line.end[1]
    assert auto.line.downstream[1] > auto.line.start[1]


def test_static_or_short_tracks_give_none():
    still = {1: moving_box(500, 300, 0.5, 0)}  # parked box
    short = {2: moving_box(500, 300, -50, 0, n=3)}  # seen in too few frames
    assert line_from_tracks(still | short, 1280, 720) is None


def test_median_ignores_one_odd_track():
    tracks = {i: moving_box(1000, 300 + 20 * i, -40, 0) for i in range(4)}
    tracks[99] = moving_box(200, 100, 0, 40)  # one track going down (e.g. a hand)
    auto = line_from_tracks(tracks, 1280, 720)
    assert auto.direction == "direita → esquerda"
