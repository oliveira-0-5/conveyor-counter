"""Build the synthetic (copy-paste) dataset and the dataset configs for training.

For every real image of a split, VARIANTS new images are made: the real image with its
real box labels, plus 1-3 pasted objects (bag / bottle / box) taken from cut-outs of
the SAME split. Sizes follow the real boxes already in the image, and objects are
placed in the vertical band where those boxes sit (roughly: on the belt).

Outputs
    data/processed/synthetic/<split>/{images,labels}
    data/processed/data_real.yaml   train/val/test = real only       (experiment A)
    data/processed/data_mixed.yaml  train/val = real + synthetic     (experiment B)
    data/processed/data_syn_test.yaml  test = synthetic only (bag/bottle metrics)
    data/processed/data_pseudo.yaml train = real + synthetic + auto-labelled domain
                                    frames (experiment C; see autolabel.py)

Usage:
    uv run python -m conveyor_counter.build_synthetic
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from conveyor_counter.classes import CLASS_ID, CLASSES
from conveyor_counter.cutouts import CUTOUT_DIR
from conveyor_counter.paths import PROCESSED_DIR, REPORTS_DIR
from conveyor_counter.synthetic import Box, find_free_spot, match_brightness, paste, resize_cutout

SEED = 42
SPLITS = ("train", "val", "test")
VARIANTS = 2
PASTES_PER_IMAGE = (1, 3)
CLASS_WEIGHTS = {"bag": 0.45, "bottle": 0.35, "box": 0.20}
# Pasted height relative to the median real box height in the image.
HEIGHT_FACTOR = {"box": (0.8, 1.2), "bag": (0.6, 1.1), "bottle": (0.5, 0.9)}

REAL_DIR = PROCESSED_DIR / "boxes"
SYN_DIR = PROCESSED_DIR / "synthetic"


def read_yolo(label: Path, width: int, height: int) -> list[tuple[int, Box]]:
    """YOLO label file -> [(class_id, (x1, y1, x2, y2) in pixels)]."""
    out = []
    for line in label.read_text().splitlines():
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        out.append((int(c), (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return out


def write_yolo(path: Path, items: list[tuple[int, Box]], width: int, height: int) -> None:
    lines = []
    for c, (x1, y1, x2, y2) in items:
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{c} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    path.write_text("\n".join(lines) + "\n")


def load_cutouts(split: str) -> dict[str, list[np.ndarray]]:
    lib: dict[str, list[np.ndarray]] = {}
    for cls in CLASS_WEIGHTS:
        files = sorted((CUTOUT_DIR / split / cls).glob("*.png"))
        lib[cls] = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in files]
    return lib


def compose(
    image: np.ndarray,
    labels: list[tuple[int, Box]],
    cutouts: dict[str, list[np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, Box]]]:
    """Paste 1-3 random cut-outs onto `image`; returns new image and all labels."""
    h_img, w_img = image.shape[:2]
    heights = [b[3] - b[1] for _, b in labels]
    ref_h = float(np.median(heights)) if heights else 0.25 * h_img
    if labels:  # band where real boxes sit, a little wider
        top = min(b[1] for _, b in labels) - 0.3 * ref_h
        bottom = max(b[3] for _, b in labels) + 0.3 * ref_h
    else:
        top, bottom = 0.0, float(h_img)

    classes = [c for c in CLASS_WEIGHTS if cutouts[c]]
    probs = np.array([CLASS_WEIGHTS[c] for c in classes])
    out, items = image, list(labels)
    for _ in range(rng.integers(PASTES_PER_IMAGE[0], PASTES_PER_IMAGE[1] + 1)):
        cls = str(rng.choice(classes, p=probs / probs.sum()))
        rgba = cutouts[cls][rng.integers(len(cutouts[cls]))]
        lo, hi = HEIGHT_FACTOR[cls]
        rgba = resize_cutout(rgba, max(8, int(ref_h * rng.uniform(lo, hi))))
        if rng.random() < 0.5:
            rgba = rgba[:, ::-1].copy()
        oh, ow = rgba.shape[:2]
        spot = find_free_spot(
            (h_img, w_img), (oh, ow), [b for _, b in items], rng, (int(top), int(bottom - oh))
        )
        if spot is None:
            continue
        x, y = spot
        rgba = match_brightness(rgba, out[y : y + oh, x : x + ow], strength=rng.uniform(0.2, 0.6))
        out, box = paste(out, rgba, x, y)
        items.append((CLASS_ID[cls], box))
    return out, items


def build_split(split: str) -> pd.DataFrame:
    rng = np.random.default_rng([SEED, SPLITS.index(split)])
    cutouts = load_cutouts(split)
    img_out, lab_out = SYN_DIR / split / "images", SYN_DIR / split / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_path in sorted((REAL_DIR / split / "images").glob("*.jpg")):
        image = cv2.imread(str(img_path))
        h, w = image.shape[:2]
        labels = read_yolo(REAL_DIR / split / "labels" / f"{img_path.stem}.txt", w, h)
        for v in range(VARIANTS):
            new_img, items = compose(image, labels, cutouts, rng)
            name = f"syn_{img_path.stem[:40]}_{v}"
            cv2.imwrite(str(img_out / f"{name}.jpg"), new_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_yolo(lab_out / f"{name}.txt", items, w, h)
            for c, _ in items[len(labels) :]:
                rows.append({"split": split, "image": name, "pasted_class": CLASSES[c]})
    return pd.DataFrame(rows)


def write_configs() -> None:
    def cfg(train: list[str], val: list[str], test: list[str]) -> dict:
        return {
            "path": str(PROCESSED_DIR.resolve()),
            "train": train,
            "val": val,
            "test": test,
            "names": dict(enumerate(CLASSES)),
        }

    real = {s: f"boxes/{s}/images" for s in SPLITS}
    syn = {s: f"synthetic/{s}/images" for s in SPLITS}
    configs = {
        "data_real.yaml": cfg([real["train"]], [real["val"]], [real["test"]]),
        "data_mixed.yaml": cfg(
            [real["train"], syn["train"]], [real["val"], syn["val"]], [real["test"]]
        ),
        "data_syn_test.yaml": cfg([syn["train"]], [syn["val"]], [syn["test"]]),
        "data_pseudo.yaml": cfg(
            [real["train"], syn["train"], "pseudo/train/images"],
            [real["val"], syn["val"]],
            [real["test"]],
        ),
    }
    for name, data in configs.items():
        (PROCESSED_DIR / name).write_text(yaml.safe_dump(data, sort_keys=False))


def main() -> None:
    if SYN_DIR.exists():
        shutil.rmtree(SYN_DIR)
    stats = pd.concat([build_split(s) for s in SPLITS])
    write_configs()
    stats.to_csv(REPORTS_DIR / "dataset" / "synthetic_pastes.csv", index=False)
    print(pd.crosstab(stats["pasted_class"], stats["split"], margins=True))


if __name__ == "__main__":
    main()
