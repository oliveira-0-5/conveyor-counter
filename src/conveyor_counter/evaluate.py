"""Stage 6: detection metrics (mAP) for the COCO baseline and models A/B/C, with bootstrap CIs.

One mAP implementation for every model (supervision's COCO-style MeanAveragePrecision),
so numbers are comparable with each other. Ultralytics `val` uses a slightly different
interpolation; it is run as a cross-check only.

Test sets:
- real_test:   26 real images (dataset 1 + 2), only `box` annotated. The fair "same test"
               for A, B and C, and the in-domain number.
- syn_test:    52 synthetic images (bag / bottle / box pasted on real test backgrounds).
- domain_test: hand-annotated domain frames, used ONLY if data/labels/dominio/test exists
               (annotation was optional; see docs/anotacao.md).

The COCO model has no "box" class, so it is scored class-agnostic (every detection counts
as a box) after removing `person`: its best possible case. A/B/C are scored per class
(a box predicted as `bag` is a miss) and also class-agnostic, to separate "did not find
it" from "found it but called it the wrong thing".

Small test set (26 images): differences between models come with a bootstrap 95 % CI
(images resampled with replacement; the same resamples for all models, so the CI of a
difference is paired).

Usage:
    uv run python -m conveyor_counter.evaluate
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from supervision.metrics import MeanAveragePrecision
from ultralytics import YOLO

from conveyor_counter.build_synthetic import read_yolo
from conveyor_counter.classes import CLASS_ID, CLASSES
from conveyor_counter.paths import LABELS_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

EVAL_DIR = REPORTS_DIR / "evaluation"
MODELS = {
    "COCO": "yolo26n.pt",
    "A_real": "yolo26n_real.pt",
    "B_mixed": "yolo26n_mixed.pt",
    "C_pseudo": "yolo26n_pseudo.pt",
}
SPLITS = {
    "real_test": PROCESSED_DIR / "boxes" / "test",
    "syn_test": PROCESSED_DIR / "synthetic" / "test",
    "domain_test": LABELS_DIR / "dominio" / "test",  # optional, YOLO layout images/ labels/
}
PRED_CONF = 0.001  # mAP integrates over all thresholds: keep (almost) every detection
N_BOOT = 1000
SEED = 42


@dataclass
class Sample:
    image: Path
    target: sv.Detections


def load_split(split_dir: Path) -> list[Sample]:
    """Images + YOLO labels -> pixel-space targets.

    A Label Studio export carries its own class order in classes.txt; if present, its
    ids are remapped to the project's (CLASS_ID). An image without a label file has no
    objects (a valid negative example).
    """
    remap = None
    if (split_dir / "classes.txt").exists():
        names = (split_dir / "classes.txt").read_text().split()
        remap = {i: CLASS_ID[n] for i, n in enumerate(names)}
    samples = []
    for img_path in sorted((split_dir / "images").glob("*.jpg")):
        h, w = cv2.imread(str(img_path)).shape[:2]
        label = split_dir / "labels" / f"{img_path.stem}.txt"
        items = read_yolo(label, w, h) if label.exists() else []
        cls = np.array([remap[c] if remap else c for c, _ in items], dtype=int)
        xyxy = np.array([b for _, b in items], dtype=float).reshape(-1, 4)
        samples.append(Sample(img_path, sv.Detections(xyxy=xyxy, class_id=cls)))
    return samples


def predict(model: YOLO, samples: list[Sample], device: str | None = None) -> list[sv.Detections]:
    out = []
    for s in samples:
        r = model.predict(str(s.image), conf=PRED_CONF, verbose=False, device=device)[0]
        out.append(sv.Detections.from_ultralytics(r))
    return out


def coco_as_boxes(det: sv.Detections, names: dict[int, str]) -> sv.Detections:
    """COCO baseline: drop people, relabel everything else as class 0 (box)."""
    keep = np.array([names[int(c)] != "person" for c in det.class_id], dtype=bool)
    d = det[keep] if len(det) else det
    d.class_id = np.zeros(len(d), dtype=int)
    return d


def mean_ap(
    preds: list[sv.Detections], targets: list[sv.Detections], agnostic: bool = False
) -> object:
    return MeanAveragePrecision(class_agnostic=agnostic).update(preds, targets).compute()


def bootstrap_map(
    preds: list[sv.Detections],
    targets: list[sv.Detections],
    indices: np.ndarray,
    agnostic: bool = False,
) -> np.ndarray:
    """mAP50-95 for each bootstrap resample (rows of `indices` = image indices)."""
    return np.array(
        [
            mean_ap([preds[i] for i in idx], [targets[i] for i in idx], agnostic).map50_95
            for idx in indices
        ]  # fmt: skip
    )


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def per_class_ap(result: object) -> dict[str, float]:
    """AP50-95 per class name from a supervision result."""
    ap = result.ap_per_class.mean(axis=1)  # mean over IoU thresholds 0.50:0.95
    return {CLASSES[int(c)]: float(a) for c, a in zip(result.matched_classes, ap, strict=True)}


def evaluate(device: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows, boot_rows = [], []
    for split, split_dir in SPLITS.items():
        if not (split_dir / "images").is_dir():
            print(f"{split}: not available, skipped")
            continue
        samples = load_split(split_dir)
        targets = [s.target for s in samples]
        n = len(samples)
        idx = rng.integers(0, n, size=(N_BOOT, n))  # same resamples for every model
        boots: dict[str, np.ndarray] = {}
        for tag, weights in MODELS.items():
            model = YOLO(str(MODELS_DIR / weights))
            preds = predict(model, samples, device)
            if tag == "COCO":
                preds = [coco_as_boxes(p, model.names) for p in preds]
            modes = [True] if tag == "COCO" else [False, True]
            for agnostic in modes:
                res = mean_ap(preds, targets, agnostic)
                row = {
                    "split": split,
                    "model": tag,
                    "mode": "agnostic" if agnostic else "per_class",
                    "images": n,
                    "objects": int(sum(len(t) for t in targets)),
                    "map50": round(res.map50, 3),
                    "map50_95": round(res.map50_95, 3),
                    "map50_95_small": round(res.small_objects.map50_95, 3),
                    "map50_95_medium": round(res.medium_objects.map50_95, 3),
                    "map50_95_large": round(res.large_objects.map50_95, 3),
                }
                if not agnostic:
                    row |= {f"ap_{k}": round(v, 3) for k, v in per_class_ap(res).items()}
                if split == "real_test":  # CIs only where the test set is real and small
                    b = bootstrap_map(preds, targets, idx, agnostic)
                    boots[f"{tag}_{row['mode']}"] = b
                    row["ci_low"], row["ci_high"] = (round(v, 3) for v in ci(b))
                rows.append(row)
                print(row)
        # paired differences against the in-domain reference (A) and between B and C
        for a, b in [("C_pseudo", "A_real"), ("C_pseudo", "B_mixed"), ("B_mixed", "A_real")]:
            key_a, key_b = f"{a}_per_class", f"{b}_per_class"
            if key_a in boots and key_b in boots:
                d = boots[key_a] - boots[key_b]
                lo, hi = ci(d)
                boot_rows.append(
                    {
                        "split": split,
                        "diff": f"{a} - {b}",
                        "mean": round(float(d.mean()), 3),
                        "ci_low": round(lo, 3),
                        "ci_high": round(hi, 3),
                        "p_le_0": round(float((d <= 0).mean()), 3),
                    }  # fmt: skip
                )
    metrics, diffs = pd.DataFrame(rows), pd.DataFrame(boot_rows)
    metrics.to_csv(EVAL_DIR / "detection_metrics.csv", index=False)
    diffs.to_csv(EVAL_DIR / "bootstrap_differences.csv", index=False)
    return metrics, diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="e.g. cpu, 0 (default: auto)")
    args = parser.parse_args()
    metrics, diffs = evaluate(args.device)
    print(metrics.to_string())
    print(diffs.to_string())


if __name__ == "__main__":
    main()
