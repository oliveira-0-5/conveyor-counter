"""Build the cut-out library used by copy-paste: bags/bottles from COCO, boxes from Roboflow.

Output: data/processed/cutouts/<split>/<class>/<name>.png (BGRA, transparent background)
        reports/dataset/cutouts.csv (one row per cut-out, with its source)

Split rule (avoids leakage): a cut-out inherits the split of the image it came from.
- Roboflow boxes: the split decided in prepare_dataset (manifest.csv).
- COCO objects: COCO images are split ~70/15/15 with the same group splitter, so two
  objects from one COCO photo never end up in different sets.

COCO filters keep only clean, whole objects:
- not "crowd" annotations, a single polygon (several = object split by an occluder);
- at least MIN_SIDE px on each side (small cut-outs upscale into blur);
- not touching the image border (truncated objects);
- polygon fills >= MIN_FILL of its box (very low fill = thin/odd shape or heavy occlusion).

Usage:
    uv run python -m conveyor_counter.cutouts
"""

import json
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from conveyor_counter.paths import PROCESSED_DIR, RAW_DIR, REPORTS_DIR, ROBOFLOW_DIR
from conveyor_counter.split import split_groups
from conveyor_counter.synthetic import cutout_from_mask, polygon_mask

SEED = 42
COCO_DIR = RAW_DIR / "coco"
COCO_ANN = COCO_DIR / "annotations" / "instances_val2017.json"
COCO_IMG_DIR = COCO_DIR / "val2017"
CUTOUT_DIR = PROCESSED_DIR / "cutouts"

COCO_TO_CLASS = {"suitcase": "bag", "handbag": "bag", "backpack": "bag", "bottle": "bottle"}
MIN_SIDE = 60
MIN_FILL = 0.45
BORDER_PX = 2


def select_coco_instances(coco: dict) -> pd.DataFrame:
    """Filter COCO annotations to clean, whole objects of the classes we need."""
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    rows = []
    for ann in coco["annotations"]:
        name = cat_name[ann["category_id"]]
        if name not in COCO_TO_CLASS or ann["iscrowd"]:
            continue
        seg = ann["segmentation"]
        if not isinstance(seg, list) or len(seg) != 1:
            continue
        x, y, w, h = ann["bbox"]
        im = images[ann["image_id"]]
        touches_border = (
            x <= BORDER_PX
            or y <= BORDER_PX
            or x + w >= im["width"] - BORDER_PX
            or y + h >= im["height"] - BORDER_PX
        )
        if min(w, h) < MIN_SIDE or touches_border or ann["area"] / (w * h) < MIN_FILL:
            continue
        rows.append(
            {
                "ann_id": ann["id"],
                "image_id": ann["image_id"],
                "coco_class": name,
                "cls": COCO_TO_CLASS[name],  # "class" is a Python keyword
                "polygon": seg[0],
                "file_name": im["file_name"],
                "url": im["coco_url"],
                "height": im["height"],
                "width": im["width"],
            }
        )
    df = pd.DataFrame(rows)
    df["split"] = split_groups(df["image_id"].tolist(), seed=SEED)
    return df


def download(url: str, dest: Path) -> None:
    """Download once; later runs reuse the cached file."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(dest)


def save_cutout(rgba: np.ndarray, split: str, cls: str, name: str) -> Path:
    path = CUTOUT_DIR / split / cls / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), rgba)
    return path


def coco_cutouts() -> list[dict]:
    coco = json.loads(COCO_ANN.read_text())
    selected = select_coco_instances(coco)
    rows = []
    for r in selected.itertuples():
        img_path = COCO_IMG_DIR / r.file_name
        download(r.url, img_path)
        image = cv2.imread(str(img_path))
        poly = np.array(r.polygon, dtype=np.float32).reshape(-1, 2)
        rgba = cutout_from_mask(image, polygon_mask([poly], r.height, r.width))
        path = save_cutout(rgba, r.split, r.cls, f"coco_{r.ann_id}")
        rows.append(
            {
                "path": path.relative_to(CUTOUT_DIR).as_posix(),
                "class": r.cls,
                "split": r.split,
                "source": f"coco:{r.image_id}:{r.ann_id} ({r.coco_class})",
            }
        )
    return rows


def roboflow_box_cutouts() -> list[dict]:
    """Box cut-outs from dataset 1 polygons, keeping each image's split from manifest.csv."""
    manifest = pd.read_csv(REPORTS_DIR / "dataset" / "manifest.csv")
    keep = manifest[(manifest["source"] == "box_conveyor") & (manifest["split"] != "removed")]
    split_of = dict(zip(keep["image"], keep["split"], strict=True))
    rows = []
    for label in sorted(ROBOFLOW_DIR.glob("*/labels/*.txt")):
        image_path = label.parent.parent / "images" / f"{label.stem}.jpg"
        split = split_of.get(image_path.name)
        if split is None:
            continue
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        for k, line in enumerate(label.read_text().splitlines()):
            parts = line.split()
            if len(parts) < 7:  # rectangles carry background: polygons only
                continue
            poly = np.array(parts[1:], dtype=np.float32).reshape(-1, 2) * (w, h)
            x1, y1 = poly.min(axis=0)
            x2, y2 = poly.max(axis=0)
            if x1 <= BORDER_PX or y1 <= BORDER_PX or x2 >= w - BORDER_PX or y2 >= h - BORDER_PX:
                continue  # truncated by the frame edge
            if min(x2 - x1, y2 - y1) < MIN_SIDE:
                continue
            rgba = cutout_from_mask(image, polygon_mask([poly], h, w))
            path = save_cutout(rgba, split, "box", f"rf_{label.stem[:24]}_{k}")
            rows.append(
                {
                    "path": path.relative_to(CUTOUT_DIR).as_posix(),
                    "class": "box",
                    "split": split,
                    "source": f"box_conveyor:{image_path.name}:{k}",
                }
            )
    return rows


def main() -> None:
    if CUTOUT_DIR.exists():
        shutil.rmtree(CUTOUT_DIR)
    rows = roboflow_box_cutouts() + coco_cutouts()
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "dataset" / "cutouts.csv", index=False)
    print(pd.crosstab(df["class"], df["split"], margins=True))


if __name__ == "__main__":
    main()
