"""Open Images V7 "Box" images, to widen what model D has seen (dataset v2, stage 9).

Why: model D (Roboflow + Glamma + Parcel2D) scored well on its own test set but found
no box at all in two real videos: large, blurred boxes filmed close-up (mixkit) and a
dim warehouse (5370836). Every v2 source is one kind of scene; what is missing is
variety of viewpoint, scale and context. Open Images' "Box" class (/m/025dyy) brings
cardboard, gift, wooden and printed boxes in thousands of unrelated photos.

Licences: annotations CC BY 4.0 (Google); images CC BY 2.0 per the Open Images site
(each image's author is listed in Google's image metadata files). Training only;
no Open Images photo is published (some show people).

Selection:
- images whose every "Box" annotation is a single, real object: no IsGroupOf (one
  rectangle around a pile), no IsDepiction (a drawing/photo of a box), no IsInside
  (photo taken from inside the box);
- train: at most N_TRAIN images, seeded random sample, so Open Images does not drown
  the conveyor sources (v2 train has ~680 images);
- Open Images' own validation -> our val, its test -> our test.
Images are downloaded from the public Open Images bucket and stored with the longest
side at MAX_SIDE px (training runs at 640).

Usage:
    uv run python -m conveyor_counter.openimages_boxes
"""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from conveyor_counter.paths import DATA_DIR, RAW_DIR

BOX_LABEL = "/m/025dyy"
OI_DIR = RAW_DIR / "openimages"
OUT_DIR = DATA_DIR / "interim" / "openimages"
CSV = {
    "train": OI_DIR / "oidv6-train-annotations-bbox.csv",
    "val": OI_DIR / "validation-annotations-bbox.csv",
    "test": OI_DIR / "test-annotations-bbox.csv",
}
BUCKET = {"train": "train", "val": "validation", "test": "test"}
URL = "https://open-images-dataset.s3.amazonaws.com/{folder}/{image_id}.jpg"
N_TRAIN = 1200
MAX_SIDE = 1024
SEED = 42


def select(annotations: pd.DataFrame) -> pd.DataFrame:
    """Box rows of the images whose every Box annotation is a single, real object."""
    b = annotations[annotations["LabelName"] == BOX_LABEL]
    flags = b.groupby("ImageID")[["IsGroupOf", "IsDepiction", "IsInside"]].max()
    clean = flags[(flags == 0).all(axis=1)].index
    return b[b["ImageID"].isin(clean)]


def fetch(split: str, image_id: str) -> bool:
    dest = OUT_DIR / split / f"{image_id}.jpg"
    if dest.exists():
        return True
    try:
        url = URL.format(folder=BUCKET[split], image_id=image_id)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = np.frombuffer(r.read(), np.uint8)
    except OSError:
        return False
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return False
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return True


def load_boxes() -> pd.DataFrame:
    return pd.read_csv(OUT_DIR / "boxes.csv")


def image_path(split: str, image_id: str) -> Path:
    return OUT_DIR / split / f"{image_id}.jpg"


def main() -> None:
    rows = []
    for split, csv in CSV.items():
        cols = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf",
                "IsDepiction", "IsInside"]  # fmt: skip
        boxes = select(pd.read_csv(csv, usecols=cols))
        ids = sorted(boxes["ImageID"].unique())
        if split == "train" and len(ids) > N_TRAIN:
            ids = sorted(np.random.default_rng(SEED).choice(ids, N_TRAIN, replace=False))
        with ThreadPoolExecutor(16) as pool:
            ok = list(pool.map(lambda i, s=split: fetch(s, i), ids))
        got = {i for i, k in zip(ids, ok, strict=True) if k}
        kept = boxes[boxes["ImageID"].isin(got)].assign(split=split)
        rows.append(kept)
        print(f"{split}: {len(got)}/{len(ids)} images, {len(kept)} boxes")
    out = pd.concat(rows)[["split", "ImageID", "XMin", "XMax", "YMin", "YMax"]]
    out.to_csv(OUT_DIR / "boxes.csv", index=False)


if __name__ == "__main__":
    main()
