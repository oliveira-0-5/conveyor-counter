import math

import numpy as np
import pandas as pd
import pytest

from conveyor_counter.operations import (
    Alert,
    c_chart_limits,
    control_chart,
    jam_alerts,
    min_window_s,
    no_crossing_alerts,
    slowdown_alerts,
    split_stops,
    summarize,
    throughput,
)


def test_throughput_windows_and_rate() -> None:
    df = throughput([1, 2, 11, 25, 29.9, 31], duration_s=30, window_s=10)
    assert df["count"].tolist() == [2, 1, 2]  # event at 31 s is past the last full window
    assert df["per_minute"].tolist() == [12, 6, 12]


def test_c_chart_limits_poisson() -> None:
    c, lcl, ucl = c_chart_limits([16, 16, 16])
    assert (c, lcl, ucl) == (16, 16 - 12, 16 + 12)
    assert c_chart_limits([1, 1])[1] == 0  # lower limit never negative
    with pytest.raises(ValueError):
        c_chart_limits([])


def test_slowdown_flags_only_windows_below_lcl() -> None:
    windows = pd.DataFrame({"start_s": [0, 10, 20], "count": [9, 2, 8]})
    alerts = slowdown_alerts(windows, window_s=10, lcl=3.0)
    assert [(a.start_s, a.end_s) for a in alerts] == [(10, 20)]


def test_no_crossings_ignores_leading_gap_but_not_trailing() -> None:
    # 0-10 s: first box still on its way to the line -> not an alert
    alerts = no_crossing_alerts([10, 12, 30, 35], duration_s=60, max_gap_s=15)
    assert [(a.start_s, a.end_s) for a in alerts] == [(12, 30), (35, 60)]
    assert no_crossing_alerts([], duration_s=60, max_gap_s=15) == []


def test_consecutive_long_gaps_merge_into_one_alert() -> None:
    # slowdown: one box every 20 s between 10 s and 70 s -> one alert, not three
    alerts = no_crossing_alerts([0, 2, 4, 6, 8, 10, 30, 50, 70, 72, 74], 76, max_gap_s=6)
    assert [(a.start_s, a.end_s) for a in alerts] == [(10, 70)]
    assert "2 passagens" in alerts[0].detail


def test_min_window_gives_positive_lower_limit() -> None:
    w = min_window_s(rate_per_min=30)  # 30/min -> 9 boxes take 18 s
    assert w == 18
    assert c_chart_limits([31 * w / 60])[1] > 0
    assert c_chart_limits([30 * w / 60])[1] == 0  # exactly c = 9 -> limit at 0


def test_jam_detected_only_for_long_stationary_runs() -> None:
    fps = 10
    rows = [(1, f, 100 + f * 5, 50) for f in range(10)]  # moving
    rows += [(1, f, 150 + (f % 2), 50) for f in range(10, 40)]  # stopped 3 s (jitter 1 px)
    rows += [(1, f, 150 + (f - 39) * 5, 50) for f in range(40, 50)]  # moving again
    rows += [(2, f, 300 + (f % 2), 80) for f in range(0, 5)]  # stopped only 0.4 s
    pos = pd.DataFrame(rows, columns=["track_id", "frame", "x", "y"])
    alerts = jam_alerts(pos, fps=fps, min_stationary_s=2.0, tol_px=4)
    assert len(alerts) == 1 and "#1" in alerts[0].detail
    assert alerts[0].end_s - alerts[0].start_s >= 2.0


def test_summarize_basic_numbers() -> None:
    events = pd.DataFrame({"time_s": [2.0, 4.0, 8.0]})
    tracks = pd.DataFrame(
        {
            "first_s": [0.0, 1.0, 5.0, 0.0],
            "last_s": [3.0, 5.0, 9.0, 1.0],
            "counted": [True, True, True, False],
        }
    )
    stops = [Alert("linha_parada", 10.0, 15.0, "")]
    s = summarize(events, tracks, duration_s=20, stop_alerts=stops)
    assert s["total"] == 3 and s["por_minuto"] == 9.0
    assert s["intervalo_medio_s"] == 3.0
    assert s["passagem_mediana_s"] == 4.0
    assert math.isclose(s["disponibilidade"], 1 - 5 / 20)


def _positions(tracks: dict[int, list[tuple[int, float]]]) -> pd.DataFrame:
    rows = [(tid, f, x, 50.0) for tid, pts in tracks.items() for f, x in pts]
    return pd.DataFrame(rows, columns=["track_id", "frame", "x", "y"])


def _move_then_stop(x0: float, n_move: int = 10, n_still: int = 30) -> list[tuple[int, float]]:
    """Moves left 10 px/frame for n_move frames, then stays put."""
    pts = [(f, x0 - 10 * f) for f in range(n_move)]
    return pts + [(f, x0 - 10 * (n_move - 1)) for f in range(n_move, n_move + n_still)]


def test_everything_stopping_together_is_a_belt_stop_not_jams() -> None:
    fps = 10
    pos = _positions({tid: _move_then_stop(300.0 * tid) for tid in (1, 2, 3)})
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert len(stops) == 1 and jams == []
    assert "3 objetos" in stops[0].detail


def test_one_object_stopping_among_moving_ones_is_a_jam() -> None:
    fps = 10
    tracks = {1: _move_then_stop(300.0)}  # gets stuck
    tracks[2] = [(f, 900.0 - 10 * f) for f in range(40)]  # keeps moving
    pos = _positions(tracks)
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert stops == [] and [a.track_id for a in jams] == [1]


def test_never_moving_objects_are_scenery_not_jams() -> None:
    # a stack of boxes beside the belt: detected all the time, never moves
    fps = 10
    tracks = {9: [(f, 50.0 + (f % 3)) for f in range(40)]}  # 2 px of detection jitter
    tracks[2] = [(f, 900.0 - 10 * f) for f in range(40)]
    pos = _positions(tracks)
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert stops == [] and jams == []


def test_belt_stop_is_found_with_scenery_in_view() -> None:
    fps = 10
    tracks = {tid: _move_then_stop(300.0 * tid) for tid in (1, 2)}
    tracks[9] = [(f, 50.0) for f in range(40)]  # scenery, visible throughout
    pos = _positions(tracks)
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert len(stops) == 1 and jams == []


def test_throughput_can_start_after_zero() -> None:
    df = throughput([5, 6, 16, 30], duration_s=30, window_s=10, start_s=5)
    assert df["start_s"].tolist() == [5, 15] and df["count"].tolist() == [2, 1]


def test_control_chart_flags_a_big_drop_only() -> None:
    # 30 boxes/min (one every 2 s) for 10 min, with a crawl (one every 10 s) at 300-400 s
    times = [t for t in np.arange(1, 600, 2.0) if not 300 <= t < 400]
    times += list(np.arange(300, 400, 10.0))
    chart = control_chart(times, duration_s=600)
    assert chart is not None
    assert abs(chart.nominal_per_min - 30) < 1
    assert chart.centre >= 16 and chart.lcl > 0  # window long enough for a positive LCL
    flagged = chart.windows[chart.windows["below_lcl"]]
    assert len(flagged) >= 1
    assert all(300 - chart.window_s < s < 400 for s in flagged["start_s"])


def test_control_chart_none_when_too_short() -> None:
    assert control_chart([1, 3, 5, 7, 9, 11], duration_s=12) is None
    assert control_chart([], duration_s=600) is None
