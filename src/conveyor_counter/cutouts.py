"""Build the cut-out library used by copy-paste: bags/bottles from COCO, boxes from Roboflow.

Boxes (v2): paper reams (dataset 1, polygons) + brown / white / printed parcels
(Parcel2D, segmentation masks), plus black recoloured versions of the Parcel2D TEST
cut-outs (synthetic.recolour), for variety in the synthetic clips. Glamma boxes are
rectangles only (a crop would carry the belt), so it gives no cut-outs. Bags/bottles
stay in the clips as unlabelled distractors.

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
from conveyor_counter.prepare_dataset_v2 import PARCEL_JPG_DIR, parcel_polygons
from conveyor_counter.split import split_groups
from conveyor_counter.synthetic import RECOLOURS, cutout_from_mask, polygon_mask, recolour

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


def polygon_box_cutouts(
    root: Path, manifest_csv: Path, source: str, prefix: str, class_id: int | None = None
) -> list[dict]:
    """Box cut-outs from YOLO polygon labels, keeping each image's split from a manifest.

    class_id: only polygons of that class (None = every class is a box).
    """
    manifest = pd.read_csv(manifest_csv)
    keep = manifest[(manifest["source"] == source) & (manifest["split"] != "removed")]
    split_of = dict(zip(keep["image"], keep["split"], strict=True))
    rows = []
    for label in sorted(root.glob("*/labels/*.txt")):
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
            if class_id is not None and parts[0] != str(class_id):
                continue
            poly = np.array(parts[1:], dtype=np.float32).reshape(-1, 2) * (w, h)
            x1, y1 = poly.min(axis=0)
            x2, y2 = poly.max(axis=0)
            if x1 <= BORDER_PX or y1 <= BORDER_PX or x2 >= w - BORDER_PX or y2 >= h - BORDER_PX:
                continue  # truncated by the frame edge
            if min(x2 - x1, y2 - y1) < MIN_SIDE:
                continue
            rgba = cutout_from_mask(image, polygon_mask([poly], h, w))
            path = save_cutout(rgba, split, "box", f"{prefix}_{label.stem[:24]}_{k}")
            rows.append(
                {
                    "path": path.relative_to(CUTOUT_DIR).as_posix(),
                    "class": "box",
                    "split": split,
                    "source": f"{source}:{image_path.name}:{k}",
                }
            )
    return rows


def parcel_cutouts(manifest_csv: Path) -> list[dict]:
    """Parcel2D cut-outs from the segmentation masks, keeping the v2 split of each image."""
    manifest = pd.read_csv(manifest_csv)
    keep = manifest[(manifest["source"] == "parcel2d") & (manifest["split"] != "removed")]
    split_of = dict(zip(keep["image"], keep["split"], strict=True))
    rows = []
    for stem, polys in parcel_polygons().items():
        split = split_of.get(f"{stem}.jpg")
        if split is None:
            continue
        image = cv2.imread(str(PARCEL_JPG_DIR / f"{stem}.jpg"))
        h, w = image.shape[:2]
        for k, flat in enumerate(polys):
            poly = np.array(flat, dtype=np.float32).reshape(-1, 2)
            x1, y1 = poly.min(axis=0)
            x2, y2 = poly.max(axis=0)
            if x1 <= BORDER_PX or y1 <= BORDER_PX or x2 >= w - BORDER_PX or y2 >= h - BORDER_PX:
                continue
            if min(x2 - x1, y2 - y1) < MIN_SIDE:
                continue
            rgba = cutout_from_mask(image, polygon_mask([poly], h, w))
            path = save_cutout(rgba, split, "box", f"p2d_{stem[:8]}_{k}")
            rows.append(
                {
                    "path": path.relative_to(CUTOUT_DIR).as_posix(),
                    "class": "box",
                    "split": split,
                    "source": f"parcel2d:{stem}:{k}",
                }
            )
    return rows


def recoloured_cutouts(rows: list[dict], sources: tuple[str, ...]) -> list[dict]:
    """Black versions of 1 in 3 TEST box cut-outs of `sources` (synthetic clips only)."""
    out = []
    picked = [r for r in rows if r["split"] == "test" and r["source"].startswith(sources)]
    for r in picked[::3]:  # 1 in 3: black boxes are a minority, not half of the belt
        rgba = cv2.imread(str(CUTOUT_DIR / r["path"]), cv2.IMREAD_UNCHANGED)
        for tone in RECOLOURS:
            name = f"{Path(r['path']).stem}_{tone}"
            path = save_cutout(recolour(rgba, tone), "test", "box", name)
            out.append(
                {
                    "path": path.relative_to(CUTOUT_DIR).as_posix(),
                    "class": "box",
                    "split": "test",
                    "source": f"{r['source']} recoloured:{tone}",
                }
            )
    return out


def main() -> None:
    if CUTOUT_DIR.exists():
        shutil.rmtree(CUTOUT_DIR)
    v1_manifest = REPORTS_DIR / "dataset" / "manifest.csv"
    v2_manifest = REPORTS_DIR / "dataset_v2" / "manifest.csv"
    boxes = polygon_box_cutouts(ROBOFLOW_DIR, v1_manifest, "box_conveyor", "rf")
    boxes += parcel_cutouts(v2_manifest)
    rows = boxes + recoloured_cutouts(boxes, ("parcel2d",)) + coco_cutouts()
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "dataset" / "cutouts.csv", index=False)
    print(pd.crosstab(df["class"], df["split"], margins=True))


if __name__ == "__main__":
    main()
