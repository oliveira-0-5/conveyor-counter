"""Place the counting line automatically from how the boxes move in the first seconds.

The demo used to ask the user for the belt direction and the line position. Now a
short pre-pass (detect + track the first PREPASS_S seconds) measures the movement:

1. every track seen in >= MIN_POINTS frames gives a displacement (last - first centre);
   tracks that barely move (< MIN_MOVE of the frame diagonal) are ignored: parked boxes,
   false positives on the background;
2. the median displacement gives the direction (robust to one odd track);
3. the line is perpendicular to it, through the middle of the span the boxes covered
   along the movement, and as long as the band they occupied across it (+ a margin);
4. the counted side ("downstream") is the side the boxes move to.

If nothing moves in the pre-pass (empty start, stopped belt), the caller falls back to
a manual line. Anchor = box centre: in close-up footage the box bottoms are often cut
by the frame edge, which makes the bottom point jump.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from conveyor_counter.pipeline import TRACKER_CFG, LineConfig

PREPASS_S = 4.0
MIN_POINTS = 5
MIN_MOVE = 0.05  # of the frame diagonal
MARGIN = 0.05  # of the frame size, added to each end of the line
DIRECTION_NAMES = {
    (-1, 0): "direita → esquerda",
    (1, 0): "esquerda → direita",
    (0, 1): "cima → baixo",
    (0, -1): "baixo → cima",
}


@dataclass(frozen=True)
class AutoLine:
    line: LineConfig
    direction: str  # one of DIRECTION_NAMES' values, for the UI
    tracks_used: int


def line_from_tracks(
    tracks: dict[int, Sequence[tuple[float, float, float, float]]], width: int, height: int
) -> AutoLine | None:
    """tracks: id -> boxes (x1, y1, x2, y2) in frame order. None if nothing moved."""
    diag = float(np.hypot(width, height))
    moves, boxes = [], []
    for seq in tracks.values():
        if len(seq) < MIN_POINTS:
            continue
        b = np.asarray(seq, dtype=float)
        centres = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])
        d = centres[-1] - centres[0]
        if np.linalg.norm(d) < MIN_MOVE * diag:
            continue
        moves.append(d)
        boxes.append(b)
    if not moves:
        return None
    dx, dy = np.median(np.array(moves), axis=0)
    allb = np.vstack(boxes)
    if abs(dx) >= abs(dy):  # horizontal movement -> vertical line
        step = (int(np.sign(dx)) or -1, 0)
        cx = (allb[:, 0] + allb[:, 2]) / 2
        x = float(np.clip((cx.min() + cx.max()) / 2, 0.2 * width, 0.8 * width))
        y1 = max(0.0, allb[:, 1].min() - MARGIN * height)
        y2 = min(float(height), allb[:, 3].max() + MARGIN * height)
        start, end = (x, y1), (x, y2)
        downstream = (x + step[0] * 0.25 * width, (y1 + y2) / 2)
    else:  # vertical movement -> horizontal line
        step = (0, int(np.sign(dy)) or 1)
        cy = (allb[:, 1] + allb[:, 3]) / 2
        y = float(np.clip((cy.min() + cy.max()) / 2, 0.2 * height, 0.8 * height))
        x1 = max(0.0, allb[:, 0].min() - MARGIN * width)
        x2 = min(float(width), allb[:, 2].max() + MARGIN * width)
        start, end = (x1, y), (x2, y)
        downstream = ((x1 + x2) / 2, y + step[1] * 0.25 * height)
    line = LineConfig(start, end, downstream, anchor="center")
    return AutoLine(line, DIRECTION_NAMES[step], len(moves))


def estimate_line(
    video: Path, model_path: Path, fps: float, width: int, height: int, device: str = "cpu"
) -> AutoLine | None:
    """Track the first PREPASS_S seconds and derive the line (see module docstring)."""
    model = YOLO(str(model_path), task="detect")
    n_max = max(MIN_POINTS * 2, int(PREPASS_S * fps))
    tracks: dict[int, list[tuple[float, float, float, float]]] = {}
    stream = model.track(
        source=str(video),
        stream=True,
        conf=0.25,
        tracker=str(TRACKER_CFG),
        persist=True,
        verbose=False,
        device=device,
    )
    for k, result in enumerate(stream):
        if k >= n_max:
            break
        b = result.boxes
        if b.id is None:
            continue
        for tid, xyxy in zip(b.id.int().tolist(), b.xyxy.tolist(), strict=True):
            tracks.setdefault(tid, []).append(tuple(xyxy))
    return line_from_tracks(tracks, width, height)
