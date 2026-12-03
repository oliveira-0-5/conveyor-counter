import math

import pandas as pd
import pytest

from conveyor_counter.operations import (
    Alert,
    c_chart_limits,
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
    alerts = no_crossing_alerts([10, 12, 40], duration_s=60, max_gap_s=15)
    assert [(a.start_s, a.end_s) for a in alerts] == [(12, 40), (40, 60)]
    assert no_crossing_alerts([], duration_s=60, max_gap_s=15) == []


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


def test_everything_still_is_a_belt_stop_not_jams() -> None:
    fps = 10
    still = {tid: [(f, 100.0 * tid) for f in range(30)] for tid in (1, 2, 3)}
    pos = _positions(still)
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert len(stops) == 1 and jams == []
    assert "3 objetos" in stops[0].detail


def test_one_still_object_among_moving_ones_is_a_jam() -> None:
    fps = 10
    tracks = {1: [(f, 100.0) for f in range(30)]}  # stuck
    tracks[2] = [(f, 500.0 - 10 * f) for f in range(30)]  # keeps moving
    pos = _positions(tracks)
    stops, jams = split_stops(jam_alerts(pos, fps, 2.0, 4), pos, fps)
    assert stops == [] and [a.track_id for a in jams] == [1]
