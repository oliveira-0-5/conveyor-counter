"""Stage 6: where and why the models fail (counting, domain shift, detection errors).

1. real_counts      A/B/C counts on the two real counting videos vs contagens.csv
                    (hand counts; empty cells = not filled in yet).
2. domain_stats     detections per frame on the RESERVED domain test frames (last 30 % of
                    each domain video, never used for training or pseudo-labels). No labels
                    exist there, so this is a proxy: it shows class confusion and silence,
                    not accuracy.
3. domain_figure    the same frames side by side for A/B/C (people blurred).
4. real_test_errors C's misses and false alarms on the real test set at the operating
                    point (conf 0.25, IoU 0.5), as a table and a figure (people blurred;
                    dataset 2 images never shown, see README).
5. syn_confusion    confusion matrices of B and C on the synthetic test (box/bag/bottle).

Usage:
    uv run python -m conveyor_counter.error_analysis
"""

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from conveyor_counter.classes import CLASSES
from conveyor_counter.dedup import iou
from conveyor_counter.evaluate import EVAL_DIR, SPLITS, load_split
from conveyor_counter.paths import (
    COUNTING_VIDEOS_DIR,
    FIGURES_DIR,
    FRAMES_DIR,
    GROUND_TRUTH_COUNTS,
    MODELS_DIR,
)
from conveyor_counter.pipeline import load_line_config, process_video, video_id
from conveyor_counter.privacy import Anonymizer

MODELS = {
    "A_real": "yolo26n_real.pt",
    "B_mixed": "yolo26n_mixed.pt",
    "C_pseudo": "yolo26n_pseudo.pt",
}
CONF, IOU = 0.25, 0.5  # operating point used by the pipeline
FIG_DIR = FIGURES_DIR / "evaluation"
# What may be published from the real test set (README / reports):
# - dataset 2 ("cnv_boxes"): never (third-party branding);
# - camera B ("Screenshot"): never (the frame is mostly workers; blurred, nothing is left);
# - camera A ("frame_"): only the belt column, cropped, AND people blurred. The person
#   detector misses workers half-hidden behind the railings, so blurring alone is not
#   a guarantee; the fixed camera makes a fixed crop possible.
PUBLISH_CROP_X = {"frame_": (680, 1500)}  # file prefix -> (x1, x2) in 1920-px frames
# BGR colours: true positive, false positive, missed ground truth
TP_COLOR, FP_COLOR, FN_COLOR = (224, 125, 37), (48, 48, 230), (0, 200, 255)


def read_hand_counts() -> dict[str, float]:
    if not GROUND_TRUTH_COUNTS.exists():
        return {}
    # utf-8-sig: the file is edited in Excel, which adds a BOM; extra columns (notes) allowed
    df = pd.read_csv(GROUND_TRUTH_COUNTS, encoding="utf-8-sig").dropna(subset=["contagem_real"])
    return {
        video_id_from_name(str(v)): float(c)
        for v, c in zip(df.video, df.contagem_real, strict=True)
    }


def video_id_from_name(name: str) -> str:
    return name.split("-")[0].split("_")[0].split(".")[0]


def real_counts() -> pd.DataFrame:
    hand = read_hand_counts()
    rows = []
    for video in sorted(COUNTING_VIDEOS_DIR.glob("*.mp4")):
        vid = video_id(video)
        for tag, weights in MODELS.items():
            res = process_video(
                video,
                MODELS_DIR / weights,
                load_line_config(vid),
                EVAL_DIR / "real_counts" / tag,
                write_video=False,
            )
            gt = hand.get(vid, float("nan"))
            rows.append(
                {
                    "video": vid,
                    "model": tag,
                    "contagem": len(res.events),
                    "contagem_real": gt,
                    "erro": len(res.events) - gt,
                }
            )
    return pd.DataFrame(rows)


def domain_frames() -> dict[str, list]:
    frames: dict[str, list] = {}
    for f in sorted((FRAMES_DIR / "dominio" / "test").glob("*.jpg")):
        frames.setdefault(f.stem.rsplit("_f", 1)[0], []).append(f)
    return frames


def domain_stats() -> pd.DataFrame:
    rows = []
    frames = domain_frames()
    for tag, weights in MODELS.items():
        model = YOLO(str(MODELS_DIR / weights))
        for vid, files in frames.items():
            counts = {c: 0 for c in CLASSES}
            for f in files:
                r = model.predict(str(f), conf=CONF, verbose=False)[0]
                for c in r.boxes.cls.cpu().numpy().astype(int):
                    counts[CLASSES[c]] += 1
            rows.append(
                {"video": vid, "model": tag, "frames": len(files)}
                | {f"{c}_por_frame": round(n / len(files), 2) for c, n in counts.items()}
            )
    return pd.DataFrame(rows)


def draw(image: np.ndarray, det: sv.Detections, names: dict[int, str]) -> np.ndarray:
    labels = [f"{names[int(c)]} {s:.2f}" for c, s in zip(det.class_id, det.confidence, strict=True)]
    t = max(2, image.shape[1] // 500)
    image = sv.BoxAnnotator(thickness=t).annotate(image, det)
    return sv.LabelAnnotator(text_scale=image.shape[1] / 1600, text_thickness=t - 1).annotate(
        image, det, labels
    )


def tile(images: list[np.ndarray], cols: int, width: int = 640) -> np.ndarray:
    resized = [cv2.resize(im, (width, round(width * im.shape[0] / im.shape[1]))) for im in images]
    h = max(im.shape[0] for im in resized)
    padded = [
        cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT) for im in resized
    ]
    while len(padded) % cols:
        padded.append(np.zeros_like(padded[0]))
    return cv2.vconcat([cv2.hconcat(padded[i : i + cols]) for i in range(0, len(padded), cols)])


def caption(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    scale = out.shape[1] / 900
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(out, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return out


def domain_figure(anon: Anonymizer) -> None:
    """Rows: models; columns: the middle reserved test frame of each domain video."""
    picks = {vid: files[len(files) // 2] for vid, files in domain_frames().items()}
    clean = {vid: anon(cv2.imread(str(f))) for vid, f in picks.items()}  # blur once, reuse
    images = []
    for tag, weights in MODELS.items():
        model = YOLO(str(MODELS_DIR / weights))
        for vid, f in picks.items():
            r = model.predict(str(f), conf=CONF, verbose=False)[0]
            img = draw(clean[vid].copy(), sv.Detections.from_ultralytics(r), model.names)
            images.append(caption(img, f"{tag} | {vid}"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FIG_DIR / "domain_shift.jpg"), tile(images, cols=len(picks)),
                [cv2.IMWRITE_JPEG_QUALITY, 85])  # fmt: skip


def match(pred: sv.Detections, target: sv.Detections) -> tuple[list, list, list]:
    """Greedy class-aware matching by IoU: (tp pred idx, fp pred idx, fn target idx)."""
    order = np.argsort(-pred.confidence) if len(pred) else []
    used, tp, fp = set(), [], []
    for i in order:
        best, best_j = IOU, None
        for j in range(len(target)):
            if j in used or target.class_id[j] != pred.class_id[i]:
                continue
            v = iou(tuple(pred.xyxy[i]), tuple(target.xyxy[j]))
            if v >= best:
                best, best_j = v, j
        if best_j is None:
            fp.append(int(i))
        else:
            used.add(best_j)
            tp.append(int(i))
    return tp, fp, [j for j in range(len(target)) if j not in used]


def real_test_errors(anon: Anonymizer) -> pd.DataFrame:
    model = YOLO(str(MODELS_DIR / MODELS["C_pseudo"]))
    rows, figs = [], []
    for s in load_split(SPLITS["real_test"]):
        r = model.predict(str(s.image), conf=CONF, verbose=False)[0]
        pred = sv.Detections.from_ultralytics(r)
        tp, fp, fn = match(pred, s.target)
        rows.append(
            {
                "image": s.image.name[:40],
                "gt": len(s.target),
                "tp": len(tp),
                "fp": len(fp),
                "fn": len(fn),
                "fp_detail": "; ".join(
                    f"{model.names[int(pred.class_id[i])]} {pred.confidence[i]:.2f}" for i in fp
                ),
            }
        )
        crop = next((v for k, v in PUBLISH_CROP_X.items() if s.image.name.startswith(k)), None)
        if (fp or fn) and crop:
            img = anon(cv2.imread(str(s.image)))
            t = max(2, img.shape[1] // 400)
            for idx, color in [(tp, TP_COLOR), (fp, FP_COLOR)]:
                for i in idx:
                    x1, y1, x2, y2 = pred.xyxy[i].astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
            for j in fn:
                x1, y1, x2, y2 = s.target.xyxy[j].astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), FN_COLOR, t)
            img = img[:, crop[0] : crop[1]]
            figs.append((len(fn), caption(img, f"TP {len(tp)} | FP {len(fp)} | FN {len(fn)}")))
    if figs:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        figs.sort(key=lambda f: -f[0])  # misses first: the most informative errors
        grid = tile([f for _, f in figs[:6]], cols=min(6, len(figs)), width=320)
        cv2.imwrite(str(FIG_DIR / "real_test_errors.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return pd.DataFrame(rows)


def syn_confusion() -> pd.DataFrame:
    samples = load_split(SPLITS["syn_test"])
    targets = [s.target for s in samples]
    rows = []
    for tag in ("B_mixed", "C_pseudo"):
        model = YOLO(str(MODELS_DIR / MODELS[tag]))
        preds = [
            sv.Detections.from_ultralytics(model.predict(str(s.image), conf=CONF, verbose=False)[0])
            for s in samples
        ]
        cm = sv.ConfusionMatrix.from_detections(
            preds, targets, classes=list(CLASSES), conf_threshold=CONF, iou_threshold=IOU
        ).matrix.astype(int)  # rows: true class (+ background), cols: predicted (+ missed)
        labels = [*CLASSES, "fundo"]
        for i, true in enumerate(labels):
            rows.append({"model": tag, "real": true} | {
                f"prev_{p if p != 'fundo' else 'nada'}": int(cm[i, j]) for j, p in enumerate(labels)
            })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    anon = Anonymizer()
    outputs = {
        "real_counts": real_counts(),
        "domain_stats": domain_stats(),
        "real_test_errors": real_test_errors(anon),
        "syn_confusion": syn_confusion(),
    }
    domain_figure(anon)
    for name, df in outputs.items():
        df.to_csv(EVAL_DIR / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string()}")


if __name__ == "__main__":
    main()
