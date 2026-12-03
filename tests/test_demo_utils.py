import numpy as np
import pandas as pd
import pytest

from conveyor_counter.counting import LineCounter
from conveyor_counter.demo_utils import (
    DIRECTIONS,
    alerts_table,
    draw_preview,
    line_from_ui,
    throughput_chart,
)
from conveyor_counter.operations import Alert, control_chart


@pytest.mark.parametrize(
    ("direction", "path"),
    [
        ("direita → esquerda", [(900, 360), (300, 360)]),
        ("esquerda → direita", [(300, 360), (900, 360)]),
        ("cima → baixo", [(640, 100), (640, 600)]),
        ("baixo → cima", [(640, 600), (640, 100)]),
    ],
)
def test_ui_line_counts_movement_in_the_chosen_direction(direction, path) -> None:
    line = line_from_ui(direction, 0.5, (0.0, 1.0), width=1280, height=720)
    forward = LineCounter(line.start, line.end, line.downstream, min_frames=1)
    backward = LineCounter(line.start, line.end, line.downstream, min_frames=1)
    for f, p in enumerate(path):
        forward.update(f, f, [(1, p, "box")])
    for f, p in enumerate(reversed(path)):
        backward.update(f, f, [(1, p, "box")])
    assert (forward.count, backward.count) == (1, 0)


def test_ui_line_extent_limits_the_segment() -> None:
    line = line_from_ui(DIRECTIONS[0], 0.25, (0.8, 0.2), width=1000, height=500)
    assert line.start == (250, 100) and line.end == (250, 400)  # extent order normalised


def test_unknown_direction_rejected() -> None:
    with pytest.raises(ValueError):
        line_from_ui("diagonal", 0.5, (0, 1), 100, 100)


def test_preview_is_rgb_same_size() -> None:
    frame = np.zeros((72, 128, 3), np.uint8)
    img = draw_preview(frame, line_from_ui(DIRECTIONS[0], 0.5, (0.1, 0.9), 128, 72))
    assert img.shape == frame.shape and img.sum() > 0


def test_alerts_table_labels_in_portuguese() -> None:
    df = alerts_table([Alert("linha_parada", 10.0, 14.0, "3 objetos parados")])
    assert df.iloc[0]["alerta"] == "Linha parada"
    assert alerts_table([]).empty


def test_throughput_chart_builds_with_and_without_limits() -> None:
    times = list(np.arange(1, 600, 2.0))
    chart = control_chart(times, 600)
    assert chart is not None
    spec = throughput_chart(chart.windows, chart).to_dict()
    assert len(spec["layer"]) == 3
    windows = pd.DataFrame({"start_s": [0, 5], "count": [1, 2], "per_minute": [12, 24]})
    assert len(throughput_chart(windows, None).to_dict()["layer"]) == 1
