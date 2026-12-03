"""Stage 5: detect -> track (ByteTrack) -> count at a line -> annotated video + CSVs.

Per frame:
1. YOLO detects objects; Ultralytics' ByteTrack (configs/bytetrack.yaml) assigns ids.
2. The anchor point of every tracked box (bottom centre by default) goes to LineCounter.
3. supervision draws boxes, short trails, the line (with an arrow for the counted
   direction) and the counter. Boxes already counted turn green and are labelled with
   their count order ("caixa 3"); raw tracker ids are not shown, because ByteTrack also
   spends ids on short-lived tracks, so they jump (1, 5, 6...) and confuse viewers.

Outputs (per video, in the chosen output folder):
    <id>_annotated.mp4   annotated video
    <id>_events.csv      one row per counted crossing: frame, time_s, track_id, class
    <id>_tracks.csv      one row per track: first/last seen, class, counted, positions
                         summary (used by operations.py for transit time and jams)

Usage:
    uv run python -m conveyor_counter.pipeline --video data/raw/videos/contagem/<file>.mp4
"""

import argparse
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
import yaml
from ultralytics import YOLO

from conveyor_counter.counting import LineCounter
from conveyor_counter.paths import CONFIGS_DIR, MODELS_DIR, REPORTS_DIR
from conveyor_counter.video import get_video_info

ANCHORS = {"bottom_center": sv.Position.BOTTOM_CENTER, "center": sv.Position.CENTER}
TRACKER_CFG = CONFIGS_DIR / "bytetrack.yaml"


@dataclass(frozen=True)
class LineConfig:
    start: tuple[float, float]
    end: tuple[float, float]
    downstream: tuple[float, float]
    anchor: str = "bottom_center"


def video_id(path: Path) -> str:
    return path.stem.split("-")[0].split("_")[0]


def load_line_config(vid: str, path: Path = CONFIGS_DIR / "lines.yaml") -> LineConfig:
    cfg = yaml.safe_load(path.read_text())
    if vid not in cfg:
        raise KeyError(f"No counting line for video '{vid}' in {path}")
    c = cfg[vid]
    return LineConfig(tuple(c["start"]), tuple(c["end"]), tuple(c["downstream"]), c["anchor"])


@dataclass
class TrackLog:
    first_frame: int
    last_frame: int
    points: list[tuple[int, float, float]] = field(default_factory=list)  # frame, x, y
    votes: Counter = field(default_factory=Counter)


@dataclass
class RunResult:
    events: pd.DataFrame
    tracks: pd.DataFrame
    fps: float
    n_frames: int
    processing_fps: float


# BGR: pending = muted blue-grey, counted = green (labelled, so never colour alone)
PENDING_COLOR, COUNTED_COLOR = sv.Color(r=120, g=144, b=168), sv.Color(r=46, g=160, b=67)


def draw_overlay(frame: np.ndarray, line: LineConfig, count: int, label: str) -> np.ndarray:
    p1 = tuple(int(v) for v in line.start)
    p2 = tuple(int(v) for v in line.end)
    t = max(2, frame.shape[1] // 600)
    cv2.line(frame, p1, p2, (0, 0, 255), t + 1)
    # arrow from the middle of the line towards the counted side
    mid = np.array([(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2])
    d = np.array(line.downstream, dtype=float) - mid
    if np.linalg.norm(d) > 0:
        tip = mid + d / np.linalg.norm(d) * frame.shape[1] * 0.05
        cv2.arrowedLine(
            frame, tuple(int(v) for v in mid), tuple(int(v) for v in tip), (0, 0, 255), t + 1,
            tipLength=0.35,
        )  # fmt: skip
    text = f"{label}: {count}"
    scale = frame.shape[1] / 1000
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    cv2.rectangle(frame, (10, 10), (30 + tw, 30 + th), (0, 0, 0), -1)
    cv2.putText(frame, text, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t)
    return frame


def process_video(
    video: Path,
    model_path: Path,
    line: LineConfig,
    out_dir: Path,
    conf: float = 0.25,
    count_classes: set[str] | None = frozenset({"box"}),
    write_video: bool = True,
    device: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> RunResult:
    """Detect, track and count one video. `on_progress(done, total)` is called every frame."""
    info = get_video_info(video)
    vid = video_id(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path), task="detect")  # task needed for exported (ONNX/OpenVINO) models
    names = model.names
    counter = LineCounter(line.start, line.end, line.downstream, count_classes=count_classes)
    tracks: dict[int, TrackLog] = {}

    t = max(2, info.width // 640)
    palette = sv.ColorPalette([PENDING_COLOR, COUNTED_COLOR])
    box_ann = sv.BoxAnnotator(color=palette, thickness=t)
    label_ann = sv.LabelAnnotator(
        color=COUNTED_COLOR, text_scale=info.width / 1800, text_thickness=max(1, t - 1)
    )
    trace_ann = sv.TraceAnnotator(color=palette, thickness=t, trace_length=int(info.fps))
    writer = None
    if write_video:
        writer = cv2.VideoWriter(
            str(out_dir / f"{vid}_annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            info.fps,
            (info.width, info.height),
        )
    label = "caixas" if count_classes == {"box"} else "objetos"

    start = time.perf_counter()
    stream = model.track(
        source=str(video),
        stream=True,
        conf=conf,
        tracker=str(TRACKER_CFG),
        persist=True,
        verbose=False,
        device=device,
    )
    n = 0
    for idx, result in enumerate(stream):
        n += 1
        det = sv.Detections.from_ultralytics(result)
        has_ids = det.tracker_id is not None and len(det) > 0
        obs = []
        if has_ids:
            anchors = det.get_anchors_coordinates(ANCHORS[line.anchor])
            for tid, (x, y), cid in zip(det.tracker_id, anchors, det.class_id, strict=True):
                cls = names[int(cid)]
                obs.append((int(tid), (float(x), float(y)), cls))
                log = tracks.setdefault(int(tid), TrackLog(idx, idx))
                log.last_frame = idx
                log.points.append((idx, float(x), float(y)))
                log.votes[cls] += 1
        counter.update(idx, idx / info.fps, obs)
        if on_progress is not None:
            on_progress(idx + 1, info.n_frames)

        if writer is not None:
            frame = result.orig_img.copy()
            if has_ids:
                order = {e.track_id: k + 1 for k, e in enumerate(counter.events)}
                counted = np.array([int(tid) in order for tid in det.tracker_id])
                lookup = counted.astype(np.int64)  # palette index: 0 pending, 1 counted
                frame = trace_ann.annotate(frame, det, custom_color_lookup=lookup)
                frame = box_ann.annotate(frame, det, custom_color_lookup=lookup)
                if counted.any():
                    done = det[counted]
                    labels = [f"caixa {order[int(tid)]}" for tid in done.tracker_id]
                    frame = label_ann.annotate(frame, done, labels)
            writer.write(draw_overlay(frame, line, counter.count, label))
    elapsed = time.perf_counter() - start
    if writer is not None:
        writer.release()

    events = pd.DataFrame(
        [
            {
                "frame": e.frame,
                "time_s": round(e.time_s, 3),
                "track_id": e.track_id,
                "class": e.class_name,
            }
            for e in counter.events
        ],
        columns=["frame", "time_s", "track_id", "class"],
    )
    counted_ids = set(events["track_id"])
    track_rows = []
    for tid, log in tracks.items():
        pts = np.array([(x, y) for _, x, y in log.points])
        track_rows.append(
            {
                "track_id": tid,
                "first_s": round(log.first_frame / info.fps, 3),
                "last_s": round(log.last_frame / info.fps, 3),
                "n_frames_seen": len(log.points),
                "class": log.votes.most_common(1)[0][0],
                "counted": tid in counted_ids,
                "path_px": float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                if len(pts) > 1
                else 0.0,
            }
        )
    tracks_df = pd.DataFrame(track_rows)
    events.to_csv(out_dir / f"{vid}_events.csv", index=False)
    tracks_df.to_csv(out_dir / f"{vid}_tracks.csv", index=False)
    # Track positions are kept for jam detection (operations.py).
    pd.DataFrame(
        [(tid, f, x, y) for tid, log in tracks.items() for f, x, y in log.points],
        columns=["track_id", "frame", "x", "y"],
    ).to_csv(out_dir / f"{vid}_positions.csv", index=False)
    return RunResult(events, tracks_df, info.fps, n, n / elapsed if elapsed else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", default="yolo26n_pseudo.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--all-classes", action="store_true", help="count every class")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "counting")
    args = parser.parse_args()

    line = load_line_config(video_id(args.video))
    classes = None if args.all_classes else {"box"}
    res = process_video(args.video, MODELS_DIR / args.model, line, args.out, args.conf, classes)
    print(
        f"{video_id(args.video)}: counted {len(res.events)} | tracks {len(res.tracks)} | "
        f"{res.n_frames} frames at {res.processing_fps:.1f} fps (incl. drawing/writing)"
    )


if __name__ == "__main__":
    main()
