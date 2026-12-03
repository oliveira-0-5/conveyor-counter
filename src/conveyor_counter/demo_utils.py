"""Helpers for the Streamlit demo (kept out of the app so they can be unit-tested).

- to_h264:        browsers cannot play OpenCV's mp4v; re-encode with the ffmpeg binary
                  shipped by imageio-ffmpeg (also downsizes large uploads).
- line_from_ui:   the user picks the belt direction and where the line goes, in % of the
                  frame; this builds the LineConfig (start, end, downstream point).
- draw_preview:   first frame with the line and an arrow showing the counted direction.
- load_samples:   the pre-processed examples in data/samples/<name>/ (make_samples.py).
- throughput_chart / alerts_table: what the results panel shows.
"""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from conveyor_counter.operations import Alert, ControlChart
from conveyor_counter.pipeline import LineConfig

DIRECTIONS = ("direita → esquerda", "esquerda → direita", "cima → baixo", "baixo → cima")
CLASS_LABELS = {"box": "caixa", "bag": "saco / mala", "bottle": "garrafa"}
ALERT_LABELS = {
    "linha_parada": "Linha parada",
    "encravamento": "Encravamento",
    "sem_passagens": "Sem passagens",
    "abrandamento": "Abrandamento",
}
# chart colours: validated palette (reports/training.md); critical = status colour, used
# only for windows below the lower control limit, always with a label in the tooltip
BAR_COLOR, CRITICAL_COLOR, RULE_COLOR = "#257de0", "#d93a3a", "#55595f"


def to_h264(src: Path, dst: Path, max_width: int = 1280, crf: int = 26) -> None:
    """Re-encode to H.264/yuv420p (plays in every browser), at most max_width wide."""
    scale = f"scale='min({max_width},iw)':-2"  # -2: even height, keeps the aspect ratio
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
        "-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)


def line_from_ui(
    direction: str, position: float, extent: tuple[float, float], width: int, height: int
) -> LineConfig:
    """Line across the belt, perpendicular to the movement.

    position: where the line is along the movement axis (0-1 of width or height);
    extent:   (from, to) along the other axis (0-1), i.e. how much of the belt it spans.
    The downstream point sits a quarter of the frame past the line, in the movement
    direction: only crossings towards it are counted.
    """
    a, b = sorted(extent)
    if direction in DIRECTIONS[:2]:  # horizontal movement -> vertical line
        x = position * width
        start, end = (x, a * height), (x, b * height)
        step = -0.25 * width if direction == DIRECTIONS[0] else 0.25 * width
        downstream = (x + step, (a + b) / 2 * height)
    elif direction in DIRECTIONS[2:]:  # vertical movement -> horizontal line
        y = position * height
        start, end = (a * width, y), (b * width, y)
        step = 0.25 * height if direction == DIRECTIONS[2] else -0.25 * height
        downstream = ((a + b) / 2 * width, y + step)
    else:
        raise ValueError(f"unknown direction: {direction}")
    return LineConfig(start, end, downstream)


def draw_preview(frame_bgr: np.ndarray, line: LineConfig) -> np.ndarray:
    """RGB image with the counting line (red) and an arrow towards the counted side."""
    img = frame_bgr.copy()
    t = max(2, img.shape[1] // 400)
    p1 = tuple(int(v) for v in line.start)
    p2 = tuple(int(v) for v in line.end)
    cv2.line(img, p1, p2, (0, 0, 255), t + 1)
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    d = np.array(line.downstream) - np.array(mid)
    tip = tuple(int(v) for v in np.array(mid) + d / np.linalg.norm(d) * img.shape[1] * 0.08)
    cv2.arrowedLine(img, mid, tip, (0, 255, 255), t + 1, tipLength=0.3)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def first_frame(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read {video}")
    return frame


@dataclass
class Sample:
    name: str
    folder: Path
    meta: dict

    @property
    def video(self) -> Path:
        return self.folder / "annotated.mp4"

    def table(self, kind: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / f"{kind}.csv")


def load_samples(root: Path) -> list[Sample]:
    samples = []
    for meta_file in sorted(root.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        samples.append(Sample(meta_file.parent.name, meta_file.parent, meta))
    return sorted(samples, key=lambda s: s.meta.get("order", 99))


def alerts_table(alerts: list[Alert]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "alerta": ALERT_LABELS.get(a.kind, a.kind),
                "início (s)": round(a.start_s, 1),
                "fim (s)": round(a.end_s, 1),
                "detalhe": a.detail.replace(".", ","),  # Portuguese decimal comma
            }
            for a in alerts
        ],
        columns=["alerta", "início (s)", "fim (s)", "detalhe"],
    )


def throughput_chart(windows: pd.DataFrame, chart: ControlChart | None) -> alt.Chart:
    """Bars = boxes per minute per window; with a c-chart, its limits as labelled rules."""
    df = windows.copy()
    width_s = float(df["start_s"].diff().median()) if len(df) > 1 else 1.0
    df["end_s"] = df["start_s"] + width_s
    df["below_lcl"] = df.get("below_lcl", False)
    df["estado"] = np.where(df["below_lcl"], "abaixo do limite inferior", "normal")
    # free margin right of the last bar for the limit labels (so they never sit on a bar)
    x_end = float(df["end_s"].max()) + (0.6 * width_s if chart is not None else 0.0)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("start_s:Q", title="tempo (s)", scale=alt.Scale(domain=[0, x_end], nice=False)),
            x2="end_s:Q",
            y=alt.Y("per_minute:Q", title="caixas por minuto"),
            y2=alt.datum(0),  # bars grow from zero (x/x2 alone gives flat marks)
            color=alt.condition(
                alt.datum.below_lcl, alt.value(CRITICAL_COLOR), alt.value(BAR_COLOR)
            ),
            tooltip=[
                alt.Tooltip("start_s:Q", title="início (s)", format=".0f"),
                alt.Tooltip("count:Q", title="caixas na janela"),
                alt.Tooltip("per_minute:Q", title="caixas/min", format=".1f"),
                alt.Tooltip("estado:N", title="estado"),
            ],
        )
    )
    layers = [bars]
    if chart is not None:
        k = 60.0 / chart.window_s  # counts per window -> per minute
        rules = pd.DataFrame(
            {
                "y": [chart.centre * k, chart.lcl * k, chart.ucl * k],
                "nome": ["LC (nominal)", "LCI", "LCS"],
                "x": [x_end] * 3,
            }
        )
        layers.append(
            alt.Chart(rules)
            .mark_rule(strokeDash=[6, 4], color=RULE_COLOR, strokeWidth=1.5)
            .encode(y="y:Q", tooltip=["nome:N", alt.Tooltip("y:Q", format=".1f")])
        )
        layers.append(
            alt.Chart(rules)
            .mark_text(align="right", dy=-7, color=RULE_COLOR)  # just above its rule
            .encode(x="x:Q", y="y:Q", text="nome:N")
        )
    return alt.layer(*layers).properties(height=260)
