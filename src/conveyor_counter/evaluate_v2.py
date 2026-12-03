"""Stage 9: does the single-class model D (dataset v2) fix the v1 failures?

Same models side by side: A (real v1), B (+ synthetic), C (+ pseudo-labels), D (v2),
E (v3 = v2 + Open Images "Box" photos; same training settings as D).
A-C are 3-class models; only their `box` predictions are kept, because only boxes are
counted (a box called "bag" is a missed box, which is exactly the v1 failure).

1. Detection on the v3 test set (box only), overall with a bootstrap 95 % CI, without
   Open Images (= the v2 test set, D's own) and per source; paired bootstrap
   differences on the same resamples.
2. Counting on the synthetic clips (new box variety + unlabelled bags/bottles as
   distractors), event-level F1 as in stage 6.
3. Counting on the real videos with a hand count (data/raw/videos/contagens.csv):
   none of them was used to train D (v2 has no pseudo-labels).

Usage:
    uv run python -m conveyor_counter.evaluate_v2
"""

import json

import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from conveyor_counter import count_benchmark
from conveyor_counter.error_analysis import read_hand_counts
from conveyor_counter.evaluate import N_BOOT, SEED, ci, load_split, mean_ap, predict
from conveyor_counter.paths import MODELS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from conveyor_counter.pipeline import load_line_config, process_video, video_id

MODELS = {
    "A_real": "yolo26n_real.pt",
    "B_mixed": "yolo26n_mixed.pt",
    "C_pseudo": "yolo26n_pseudo.pt",
    "D_v2": "yolo26n_v2.pt",
    "E_v3": "yolo26n_v3.pt",
}
OUT = REPORTS_DIR / "evaluation_v2"
TEST_DIR = PROCESSED_DIR / "boxes_v3" / "test"
MANIFEST = REPORTS_DIR / "dataset_v3" / "manifest.csv"
DIFFS = [("E_v3", "D_v2"), ("E_v3", "A_real"), ("D_v2", "A_real"), ("E_v3", "C_pseudo")]


def only_boxes(det: sv.Detections, names: dict[int, str]) -> sv.Detections:
    keep = np.array([names[int(c)] == "box" for c in det.class_id], dtype=bool)
    d = det[keep] if len(det) else det
    d.class_id = np.zeros(len(d), dtype=int)
    return d


def detection() -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = load_split(TEST_DIR)
    targets = [s.target for s in samples]
    source_of = pd.read_csv(MANIFEST).set_index("image")["source"].to_dict()
    sources = np.array([source_of[s.image.name] for s in samples])
    n = len(samples)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    rows, boots = [], {}
    for tag, weights in MODELS.items():
        model = YOLO(str(MODELS_DIR / weights))
        preds = [only_boxes(p, model.names) for p in predict(model, samples)]
        res = mean_ap(preds, targets)
        boots[tag] = np.array(
            [mean_ap([preds[i] for i in k], [targets[i] for i in k]).map50_95 for k in idx]
        )
        lo, hi = ci(boots[tag])
        row = {
            "model": tag,
            "map50": round(res.map50, 3),
            "map50_95": round(res.map50_95, 3),
            "ci_low": round(lo, 3),
            "ci_high": round(hi, 3),
        }
        k = np.where(sources != "openimages")[0]
        r = mean_ap([preds[i] for i in k], [targets[i] for i in k])
        row["map50_95_sem_openimages"] = round(r.map50_95, 3)
        for src in sorted(set(sources)):
            k = np.where(sources == src)[0]
            r = mean_ap([preds[i] for i in k], [targets[i] for i in k])
            row[f"map50_95_{src}"] = round(r.map50_95, 3)
        rows.append(row)
        print(row)
    diffs = []
    for a, b in DIFFS:
        d = boots[a] - boots[b]
        lo, hi = ci(d)
        diffs.append(
            {
                "diff": f"{a} - {b}",
                "mean": round(float(d.mean()), 3),
                "ci_low": round(lo, 3),
                "ci_high": round(hi, 3),
            }
        )
    counts = {src: int((sources == src).sum()) for src in sorted(set(sources))}
    print("test images per source:", counts)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def matched_gt(gt_times: list[float], pred_times: list[float], tol_s: float) -> list[bool]:
    """Greedy one-to-one matching by smallest time gap (as count_eval.match_events)."""
    pairs = sorted(
        (abs(g - p), i, j) for i, g in enumerate(gt_times) for j, p in enumerate(pred_times)
    )
    used_g, used_p = set(), set()
    for d, i, j in pairs:
        if d <= tol_s and i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
    return [i in used_g for i in range(len(gt_times))]


def synthetic_by_kind() -> pd.DataFrame:
    """Recall per box type (cut-out source) over all scenarios, from the saved runs."""
    rows = []
    for gt_path in sorted(count_benchmark.CLIPS_DIR.glob("*_gt.json")):
        gt = json.loads(gt_path.read_text())
        name = gt["scenario"]["name"]
        for tag in MODELS:
            pred = pd.read_csv(OUT / "synthetic" / tag / f"{name}_events.csv")["time_s"].tolist()
            hit = matched_gt([e["time_s"] for e in gt["events"]], pred, count_benchmark.TOL_S)
            rows += [
                {"model": tag, "kind": e["kind"], "hit": h}
                for e, h in zip(gt["events"], hit, strict=True)
            ]
    df = pd.DataFrame(rows)
    out = df.groupby(["kind", "model"])["hit"].agg(["sum", "count"]).reset_index()
    out["recall"] = (out["sum"] / out["count"]).round(3)
    return out.pivot(index="kind", columns="model", values="recall").assign(
        n=out.groupby("kind")["count"].first()
    )


def real_counts() -> pd.DataFrame:
    hand = read_hand_counts()
    rows = []
    for video in sorted((RAW_DIR / "videos").glob("*/*.mp4")):
        vid = video_id(video)
        if vid not in hand:
            continue
        for tag, weights in MODELS.items():
            res = process_video(
                video,
                MODELS_DIR / weights,
                load_line_config(vid),
                OUT / "real_counts" / tag,
                write_video=tag in ("D_v2", "E_v3"),
            )
            rows.append(
                {
                    "video": vid,
                    "model": tag,
                    "contagem": len(res.events),
                    "contagem_real": int(hand[vid]),
                    "erro": len(res.events) - int(hand[vid]),
                }
            )
            print(rows[-1])
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, diffs = detection()
    metrics.to_csv(OUT / "detection_metrics.csv", index=False)
    diffs.to_csv(OUT / "bootstrap_differences.csv", index=False)

    syn = count_benchmark.run(OUT, conf=0.25, models=MODELS)
    syn.to_csv(OUT / "synthetic_scores.csv", index=False)
    totals = syn.groupby("model")[["gt", "pred", "tp", "fp", "fn"]].sum()
    totals["f1"] = (2 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)).round(3)

    by_kind = synthetic_by_kind()
    by_kind.to_csv(OUT / "synthetic_recall_by_kind.csv")
    print(by_kind)

    real = real_counts()
    real.to_csv(OUT / "real_counts.csv", index=False)

    print(metrics.to_string(index=False))
    print(diffs.to_string(index=False))
    print(totals)
    print(
        real.pivot(index="video", columns="model", values="contagem").assign(
            real=real.groupby("video")["contagem_real"].first()
        )
    )


if __name__ == "__main__":
    main()
