"""Operational statistics and alerts from counting events and track positions.

Statistics
- throughput per time window (boxes per window, scaled to per minute);
- inter-arrival time between consecutive boxes (regularity of the line);
- transit time: how long each counted box was visible (proxy for belt speed);
- availability: share of time the belt was not stopped.

Alerts
- belt stopped ("linha_parada"): every object on screen is stationary at the same time
  (seen in the image, so it does not depend on boxes being counted);
- jam ("encravamento"): one object stationary while the others keep moving;
- no crossings ("sem_passagens"): nothing counted for more than `max_gap_s` seconds
  (belt running empty, or upstream problem); also fires when boxes are missed, so it is
  a symptom, not a diagnosis;
- slowdown ("abrandamento"): a window whose count falls below the lower control limit
  of a c-chart.

Why a c-chart for slowdowns: counts of independent arrivals per fixed window are
roughly Poisson, whose variance equals its mean. The classic SPC chart for counts
therefore uses centre c = mean count of a baseline period and limits c +/- 3*sqrt(c).
A point below the lower limit is very unlikely (~0.1 %) if the process is unchanged.
No hand-picked "less than X per minute" thresholds.
Caveat: the lower limit is above 0 only when c > 9, i.e. windows must hold more than
9 boxes on average (`min_window_s`); with shorter windows no slowdown can ever fire.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Alert:
    kind: str  # "linha_parada" | "encravamento" | "sem_passagens" | "abrandamento"
    start_s: float
    end_s: float
    detail: str
    track_id: int | None = None  # set for per-object alerts (jams)


def throughput(
    event_times: Sequence[float], duration_s: float, window_s: float, start_s: float = 0.0
) -> pd.DataFrame:
    """Events per consecutive window [start + k*w, start + (k+1)*w). Partial last one dropped."""
    n_windows = max(0, int((duration_s - start_s) // window_s))
    counts = np.zeros(n_windows, dtype=int)
    for t in event_times:
        k = int((t - start_s) // window_s) if t >= start_s else -1
        if 0 <= k < n_windows:
            counts[k] += 1
    return pd.DataFrame(
        {
            "start_s": start_s + np.arange(n_windows) * window_s,
            "count": counts,
            "per_minute": counts * (60.0 / window_s),
        }
    )


def c_chart_limits(baseline_counts: Sequence[int]) -> tuple[float, float, float]:
    """(centre, lower, upper) control limits for counts per window (Poisson model)."""
    if len(baseline_counts) == 0:
        raise ValueError("baseline needs at least one window")
    c = float(np.mean(baseline_counts))
    return c, max(0.0, c - 3 * math.sqrt(c)), c + 3 * math.sqrt(c)


def min_window_s(rate_per_min: float, min_c: float = 9.0) -> float:
    """Shortest window whose expected count exceeds min_c (c > 9 <=> lower limit > 0)."""
    if rate_per_min <= 0:
        return float("inf")
    return min_c * 60.0 / rate_per_min


@dataclass(frozen=True)
class ControlChart:
    """c-chart of boxes per window against a nominal rate."""

    nominal_per_min: float
    window_s: float
    centre: float
    lcl: float
    ucl: float
    baseline_end_s: float
    windows: pd.DataFrame  # start_s, count, per_minute, below_lcl


def control_chart(
    event_times: Sequence[float],
    duration_s: float,
    baseline_share: float = 0.3,
    min_c: float = 16.0,
    step_s: float = 5.0,
    min_windows: int = 4,
    nominal_per_min: float | None = None,
) -> ControlChart | None:
    """Build a c-chart, or None if the recording is too short for one.

    Nominal rate: given (in a plant it comes from the line's spec or history) or estimated
    from the first `baseline_share` of the recording after the first crossing (before it,
    the belt may simply not have brought a box yet).
    Window: long enough that the expected count c >= min_c. With c = 16 the lower limit is
    c - 3*sqrt(c) = 4, i.e. an alarm needs a window to fall to about a quarter of nominal:
    c-charts catch big drops only (subtle drifts need CUSUM/EWMA charts).
    """
    times = np.sort(np.asarray(event_times, dtype=float))
    if len(times) < 5:
        return None
    t0 = float(times[0])
    baseline_end = t0 + baseline_share * (duration_s - t0)
    if nominal_per_min is None:
        n_base = int(((times >= t0) & (times < baseline_end)).sum())
        nominal_per_min = 60.0 * n_base / max(baseline_end - t0, 1e-9)
    if nominal_per_min <= 0:
        return None
    window = math.ceil(min_window_s(nominal_per_min, min_c) / step_s) * step_s
    windows = throughput(times, duration_s, window, start_s=t0)
    if len(windows) < min_windows:
        return None
    centre, lcl, ucl = c_chart_limits([nominal_per_min * window / 60.0])
    windows["below_lcl"] = windows["count"] < lcl
    return ControlChart(nominal_per_min, window, centre, lcl, ucl, baseline_end, windows)


def slowdown_alerts(windows: pd.DataFrame, window_s: float, lcl: float) -> list[Alert]:
    """Windows whose count is strictly below the lower control limit."""
    return [
        Alert("abrandamento", r.start_s, r.start_s + window_s, f"{r.count} < LCI {lcl:.1f}")
        for r in windows.itertuples()
        if r.count < lcl
    ]


def no_crossing_alerts(
    event_times: Sequence[float], duration_s: float, max_gap_s: float
) -> list[Alert]:
    """Gaps without crossings longer than max_gap_s, from the first crossing to the end.

    The gap before the first crossing is ignored: at the start of a recording the belt
    may simply not have brought the first box to the line yet. Consecutive long gaps
    (a box now and then during a slowdown) are merged into one alert, so the operator
    sees one problem instead of a stream of alerts.
    """
    if len(event_times) == 0:
        return []
    times = [*sorted(event_times), duration_s]
    gaps = [(a, b) for a, b in zip(times[:-1], times[1:], strict=True) if b - a > max_gap_s]
    merged: list[list[float]] = []  # [start, end, number of long gaps]
    for a, b in gaps:
        if merged and merged[-1][1] == a:
            merged[-1][1], merged[-1][2] = b, merged[-1][2] + 1
        else:
            merged.append([a, b, 1])
    return [
        Alert(
            "sem_passagens",
            a,
            b,
            f"{b - a:.1f} s sem passagens"
            if n == 1
            else f"{b - a:.1f} s com só {n - 1} passagens (intervalos > {max_gap_s:.1f} s)",
        )
        for a, b, n in merged
    ]


MOVE_PX = 20.0  # a track "has moved" once it is this far from where it was first seen


def first_move(xy: np.ndarray, move_px: float = MOVE_PX) -> int | None:
    """Index of the first point farther than move_px from the first one (None = never)."""
    far = np.linalg.norm(xy - xy[0], axis=1) > move_px
    return int(np.argmax(far)) if far.any() else None


def scenery_tracks(positions: pd.DataFrame, move_px: float = MOVE_PX) -> set[int]:
    """Tracks that never moved: boxes stacked in the background, not on the belt."""
    return {
        int(tid)
        for tid, g in positions.sort_values("frame").groupby("track_id")
        if first_move(g[["x", "y"]].to_numpy(), move_px) is None
    }


def jam_alerts(
    positions: pd.DataFrame, fps: float, min_stationary_s: float, tol_px: float
) -> list[Alert]:
    """Tracks that moved, then stayed within tol_px of one point for >= min_stationary_s.

    `positions` has columns track_id, frame, x, y. A run restarts whenever the object
    moves more than tol_px away from the run's first point. Only runs that begin after
    the track has moved (first_move) count: a box that was never seen moving is part of
    the scenery (e.g. a stack next to the belt), not a stuck box. Consequence: a belt
    that is already stopped when the video starts is not reported.
    """
    alerts = []
    for tid, g in positions.sort_values("frame").groupby("track_id"):
        frames, xy = g["frame"].to_numpy(), g[["x", "y"]].to_numpy()
        moved_at = first_move(xy)
        if moved_at is None:
            continue
        run_start = 0
        for i in range(1, len(g) + 1):
            moved = i < len(g) and np.linalg.norm(xy[i] - xy[run_start]) > tol_px
            if i == len(g) or moved:
                duration = (frames[i - 1] - frames[run_start]) / fps
                if duration >= min_stationary_s and run_start >= moved_at - 1:
                    start = frames[run_start] / fps
                    alerts.append(
                        Alert(
                            "encravamento",
                            start,
                            start + duration,
                            f"objeto #{tid} parado",
                            int(tid),
                        )
                    )
                run_start = i
    return alerts


def split_stops(
    stationary: Sequence[Alert], positions: pd.DataFrame, fps: float, min_presence: float = 0.5
) -> tuple[list[Alert], list[Alert]]:
    """Separate a stopped belt from jams, given per-object stationary alerts (jam_alerts).

    Overlapping stationary intervals are merged. If every object visible during a merged
    interval (present in >= min_presence of its frames) is among the stationary ones, the
    whole belt stopped -> one "linha_parada" alert. Otherwise the stationary objects are
    stuck while others move -> their "encravamento" alerts are kept. Scenery tracks
    (never moved) do not count as "visible": a stack beside the belt is always still.
    """
    scenery = scenery_tracks(positions)
    stops: list[Alert] = []
    jams: list[Alert] = []
    for group in _overlapping_groups(sorted(stationary, key=lambda a: a.start_s)):
        start, end = min(a.start_s for a in group), max(a.end_s for a in group)
        f0, f1 = round(start * fps), round(end * fps)
        inside = positions[positions["frame"].between(f0, f1)]
        presence = inside.groupby("track_id")["frame"].nunique() / max(1, f1 - f0 + 1)
        visible = set(presence[presence >= min_presence].index) - scenery
        still = {a.track_id for a in group}
        if visible <= still and len(still) >= 2:
            stops.append(Alert("linha_parada", start, end, f"{len(still)} objetos parados"))
        else:
            jams.extend(group)
    return stops, jams


def _overlapping_groups(alerts: Sequence[Alert]) -> list[list[Alert]]:
    """Group alerts (sorted by start) whose time intervals overlap, transitively."""
    groups: list[list[Alert]] = []
    end = -math.inf
    for a in alerts:
        if a.start_s > end:  # no overlap with the current group: start a new one
            groups.append([a])
            end = a.end_s
        else:
            groups[-1].append(a)
            end = max(end, a.end_s)
    return groups


def summarize(
    events: pd.DataFrame,
    tracks: pd.DataFrame,
    duration_s: float,
    stop_alerts: Sequence[Alert],
) -> dict[str, float]:
    """Headline numbers for the report and the demo. Availability uses belt stops."""
    times = np.sort(events["time_s"].to_numpy()) if len(events) else np.array([])
    gaps = np.diff(times)
    counted = tracks[tracks["counted"]] if len(tracks) else tracks
    transit = (counted["last_s"] - counted["first_s"]).to_numpy() if len(counted) else np.array([])
    stopped = sum(a.end_s - a.start_s for a in stop_alerts)
    return {
        "total": int(len(events)),
        "por_minuto": round(len(events) / duration_s * 60, 2) if duration_s else 0.0,
        "intervalo_medio_s": round(float(gaps.mean()), 2) if len(gaps) else float("nan"),
        "intervalo_desvio_s": round(float(gaps.std()), 2) if len(gaps) else float("nan"),
        "passagem_mediana_s": round(float(np.median(transit)), 2) if len(transit) else float("nan"),
        "disponibilidade": round(float(1 - stopped / duration_s), 3)
        if duration_s
        else float("nan"),
    }


def analyze(
    events: pd.DataFrame,
    tracks: pd.DataFrame,
    positions: pd.DataFrame,
    fps: float,
    duration_s: float,
    min_stationary_s: float = 2.0,
    tol_px: float = 5.0,
    gap_factor: float = 3.0,
) -> tuple[dict[str, float], list[Alert], ControlChart | None]:
    """Statistics, all alerts and the c-chart (None if too short) from one pipeline run.

    The no-crossing threshold adapts to the line: gap_factor x median inter-arrival time.
    """
    times = np.sort(events["time_s"].to_numpy()) if len(events) else np.array([])
    max_gap = gap_factor * float(np.median(np.diff(times))) if len(times) > 2 else math.inf
    stops, jams = split_stops(jam_alerts(positions, fps, min_stationary_s, tol_px), positions, fps)
    chart = control_chart(times, duration_s)
    slow = slowdown_alerts(chart.windows, chart.window_s, chart.lcl) if chart else []
    alerts = sorted(
        [*stops, *jams, *no_crossing_alerts(times, duration_s, max_gap), *slow],
        key=lambda a: a.start_s,
    )
    return summarize(events, tracks, duration_s, stops), alerts, chart
