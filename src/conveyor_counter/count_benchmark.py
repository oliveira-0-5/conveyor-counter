"""Run the full counting pipeline on the synthetic clips and score it against exact ground truth.

For each model x scenario: detect -> track -> count, then match predicted crossing times
to the ground-truth crossing times (count_eval.match_events, tolerance TOL_S).

Outputs:
    reports/counting/synthetic_scores.csv   one row per model x scenario
    reports/counting/synthetic_ops.csv      statistics + alerts per scenario (VIDEO_MODEL)
    reports/counting/oclusao_line_sweep.csv same occlusion clip, line moved past the pillar
    reports/counting/synthetic/<model>/     events/tracks CSVs (+ annotated video for one model)

Usage:
    uv run python -m conveyor_counter.count_benchmark
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from conveyor_counter.count_eval import match_events
from conveyor_counter.operations import analyze
from conveyor_counter.paths import MODELS_DIR, REPORTS_DIR
from conveyor_counter.pipeline import LineConfig, process_video
from conveyor_counter.synthetic_clips import OUT_DIR as CLIPS_DIR

MODELS = {
    "A_real": "yolo26n_real.pt",
    "B_mixed": "yolo26n_mixed.pt",
    "C_pseudo": "yolo26n_pseudo.pt",
}
VIDEO_MODEL = "C_pseudo"  # annotated videos only for the model the demo will use
# 0.5 s: the hysteresis adds ~0.1 s and the detector's box edge differs a little from
# the cut-out's alpha box; anything further away is a different box at belt speed.
TOL_S = 0.5


def line_from_gt(gt: dict) -> LineConfig:
    ln = gt["line"]
    return LineConfig(tuple(ln["start"]), tuple(ln["end"]), tuple(ln["downstream"]))


def run(out_root: Path, conf: float, models: dict[str, str] = MODELS) -> pd.DataFrame:
    rows = []
    for tag, weights in models.items():
        for gt_path in sorted(CLIPS_DIR.glob("*_gt.json")):
            gt = json.loads(gt_path.read_text())
            name = gt["scenario"]["name"]
            res = process_video(
                CLIPS_DIR / f"{name}.mp4",
                MODELS_DIR / weights,
                line_from_gt(gt),
                out_root / "synthetic" / tag,
                conf=conf,
                write_video=tag == VIDEO_MODEL,
            )
            s = match_events([e["time_s"] for e in gt["events"]], res.events["time_s"], TOL_S)
            rows.append(
                {
                    "model": tag,
                    "scenario": name,
                    "gt": s.gt,
                    "pred": s.pred,
                    "tp": s.tp,
                    "fp": s.fp,
                    "fn": s.fn,
                    "abs_error": s.abs_error,
                    "precision": round(s.precision, 3),
                    "recall": round(s.recall, 3),
                    "f1": round(s.f1, 3),
                    "tracks": len(res.tracks),
                }
            )
            print(
                f"{tag:9s} {name:12s} gt {s.gt:3d} pred {s.pred:3d} "
                f"tp {s.tp:3d} fp {s.fp:2d} fn {s.fn:2d} f1 {s.f1:.3f}"
            )
    return pd.DataFrame(rows)


def ops_report(out_root: Path) -> pd.DataFrame:
    """Statistics and alerts (operations.analyze) for each scenario, from VIDEO_MODEL's run."""
    rows = []
    run_dir = out_root / "synthetic" / VIDEO_MODEL
    for gt_path in sorted(CLIPS_DIR.glob("*_gt.json")):
        gt = json.loads(gt_path.read_text())
        name = gt["scenario"]["name"]
        stats, alerts, _ = analyze(
            pd.read_csv(run_dir / f"{name}_events.csv"),
            pd.read_csv(run_dir / f"{name}_tracks.csv"),
            pd.read_csv(run_dir / f"{name}_positions.csv"),
            fps=gt["fps"],
            duration_s=gt["n_frames"] / gt["fps"],
        )
        alert_txt = "; ".join(f"{a.kind} {a.start_s:.1f}-{a.end_s:.1f}s" for a in alerts)
        rows.append({"scenario": name, **stats, "alertas": alert_txt})
    return pd.DataFrame(rows)


def occlusion_line_sweep(
    out_root: Path, conf: float, xs: tuple[int, ...] = (640, 560, 480)
) -> pd.DataFrame:
    """Move the line downstream of the pillar (which sits just upstream of x=640).

    The clip has constant belt speed, so moving the line by dx pixels delays every
    ground-truth crossing by dx / speed frames: GT times are shifted accordingly.
    """
    gt = json.loads((CLIPS_DIR / "oclusao_gt.json").read_text())
    speed, fps = gt["scenario"]["speed_px"], gt["fps"]
    x0 = gt["line"]["start"][0]
    (_, y1), (_, y2) = gt["line"]["start"], gt["line"]["end"]
    rows = []
    for x in xs:
        shift = (x0 - x) / speed / fps
        gt_times = [e["time_s"] + shift for e in gt["events"]]
        line = LineConfig((x, y1), (x, y2), (x - 300, (y1 + y2) / 2))
        for tag, weights in MODELS.items():
            res = process_video(
                CLIPS_DIR / "oclusao.mp4",
                MODELS_DIR / weights,
                line,
                out_root / "line_sweep" / f"{tag}_x{x}",
                conf=conf,
                write_video=False,
            )
            s = match_events(gt_times, res.events["time_s"], TOL_S)
            rows.append(
                {
                    "line_x": x,
                    "model": tag,
                    "gt": s.gt,
                    "pred": s.pred,
                    "tp": s.tp,
                    "fp": s.fp,
                    "fn": s.fn,
                    "f1": round(s.f1, 3),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "counting")
    args = parser.parse_args()
    df = run(args.out, args.conf)
    df.to_csv(args.out / "synthetic_scores.csv", index=False)
    totals = df.groupby("model")[["gt", "pred", "tp", "fp", "fn"]].sum()
    totals["f1"] = (2 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)).round(3)
    print(totals)
    ops = ops_report(args.out)
    ops.to_csv(args.out / "synthetic_ops.csv", index=False)
    print(ops.to_string())
    sweep = occlusion_line_sweep(args.out, args.conf)
    sweep.to_csv(args.out / "oclusao_line_sweep.csv", index=False)
    print(sweep.to_string())


if __name__ == "__main__":
    main()
