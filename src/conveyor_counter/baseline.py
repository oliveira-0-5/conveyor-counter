"""Stage 2 baseline: run a COCO-pretrained YOLO on the counting videos, no fine-tuning.

COCO has no "box" class, so the question is whether the model finds the boxes at all
and, if so, under which class (e.g. suitcase, book). A low confidence threshold is used
on purpose: we want to see what the model *almost* detects, not only its confident hits.

Usage:
    uv run python -m conveyor_counter.baseline --model yolo26n.pt --step 10
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from conveyor_counter.paths import COUNTING_VIDEOS_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from conveyor_counter.video import get_video_info, iter_frames

BASELINE_DIR: Path = REPORTS_DIR / "baseline"


def detect_video(model: YOLO, video: Path, step: int, conf: float) -> pd.DataFrame:
    """Run the model on every `step`-th frame and return one row per detection."""
    rows: list[dict] = []
    for idx, frame in iter_frames(video, step=step):
        result = model.predict(frame, conf=conf, verbose=False)[0]
        det = sv.Detections.from_ultralytics(result)
        for xyxy, c, cls in zip(det.xyxy, det.confidence, det.class_id, strict=True):
            x1, y1, x2, y2 = xyxy.tolist()
            rows.append(
                {
                    "video": video.stem,
                    "frame": idx,
                    "class": model.names[int(cls)],
                    "conf": float(c),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, n_sampled: dict[str, int]) -> pd.DataFrame:
    """Per video and class: number of detections, mean confidence, share of frames hit."""
    g = df.groupby(["video", "class"])
    out = g.agg(n_dets=("conf", "size"), mean_conf=("conf", "mean"), max_conf=("conf", "max"))
    out["frames_with_class"] = g["frame"].nunique()
    out["frames_sampled"] = [n_sampled[v] for v, _ in out.index]
    out["dets_per_frame"] = out["n_dets"] / out["frames_sampled"]
    return out.reset_index().sort_values(["video", "n_dets"], ascending=[True, False])


def annotate(frame: np.ndarray, dets: pd.DataFrame) -> np.ndarray:
    """Draw boxes with 'class conf' labels using supervision."""
    if dets.empty:
        return frame.copy()
    detections = sv.Detections(
        xyxy=dets[["x1", "y1", "x2", "y2"]].to_numpy(),
        confidence=dets["conf"].to_numpy(),
        class_id=np.zeros(len(dets), dtype=int),
    )
    labels = [f"{c} {p:.2f}" for c, p in zip(dets["class"], dets["conf"], strict=True)]
    out = sv.BoxAnnotator(thickness=3).annotate(frame.copy(), detections)
    return sv.LabelAnnotator(text_scale=0.8, text_thickness=2).annotate(out, detections, labels)


def save_examples(video: Path, df: pd.DataFrame, out_path: Path, n: int = 4) -> None:
    """Save a 2x2 grid of evenly spaced annotated frames."""
    sampled = sorted(df["frame"].unique()) if not df.empty else [0]
    wanted = set(np.linspace(0, get_video_info(video).n_frames - 1, n).astype(int))
    # Snap each wanted index to the nearest sampled frame, so detections exist for it.
    chosen = sorted({min(sampled, key=lambda s, w=w: abs(s - w)) for w in wanted})
    tiles = []
    for idx, frame in iter_frames(video):
        if idx in chosen:
            img = annotate(frame, df[df["frame"] == idx])
            red = (0, 0, 255)
            cv2.putText(img, f"frame {idx}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, red, 3)
            tiles.append(cv2.resize(img, (960, 540)))
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo26n.pt", help="COCO-pretrained weights")
    parser.add_argument("--step", type=int, default=10, help="process every N-th frame")
    parser.add_argument("--conf", type=float, default=0.10, help="confidence threshold")
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODELS_DIR / args.model))  # downloads into models/ on first use
    tag = Path(args.model).stem

    videos = sorted(COUNTING_VIDEOS_DIR.glob("*.mp4"))
    all_dets, n_sampled = [], {}
    for video in videos:
        n_frames = get_video_info(video).n_frames
        n_sampled[video.stem] = len(range(0, n_frames, args.step))
        df = detect_video(model, video, args.step, args.conf)
        all_dets.append(df)
        save_examples(video, df, FIGURES_DIR / "baseline" / f"{tag}_{video.stem}.jpg")

    dets = pd.concat(all_dets, ignore_index=True)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    dets.to_csv(BASELINE_DIR / f"detections_{tag}.csv", index=False)
    summary = summarize(dets, n_sampled)
    summary.to_csv(BASELINE_DIR / f"summary_{tag}.csv", index=False)
    print(summary.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
