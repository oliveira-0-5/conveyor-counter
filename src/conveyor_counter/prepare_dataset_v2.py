"""Stage 9: single-class `box` dataset with varied cardboard (dataset v2).

Why v2: the v1 model called brown cardboard boxes "bag". v1 had ~600 boxes, all paper
reams from one factory, against ~735 synthetic/pseudo "bag" examples (COCO suitcases
pasted on belts + Grounding DINO "suitcase" labels, which also hit cardboard). v2 drops
`bag` / `bottle`, adds real cardboard from two new sources and keeps only real images.

Sources (all CC BY 4.0):
- box_conveyor + count (v1, stage 3): same groups, duplicate removal and split rules.
- glamma: "Boxes on Glamma Conveyor" v3 (Roboflow Universe, boxes-jdugd). 589
  consecutive frames of ONE top-view video of brown boxes on a blue belt. Only `Box`
  is kept (`Hand`, `Person` dropped). Split in time: first 70 % train, next 15 % val,
  last 15 % test, with GLAMMA_GAP frames discarded at each boundary so near-identical
  neighbours never sit on both sides. People are visible: never published.
- parcel2d: "Parcel2D Real" (Naumann et al., CVPRW 2023, Zenodo 8031971). 390 real
  photos (1280x960) of 1-3 parcels on asphalt / by walls, outdoors: brown, white, printed
  and damaged boxes (`normal box`, `damaged box` -> `box`). Not a conveyor, but it adds
  the box appearances the other sources lack. Its own test/validation split is pooled
  and re-split: images that share a 3D model id (`model_N.obj` = the same physical
  parcel) form one group, then groups sharing a near-identical crop are merged (v1 rule).
  PNGs are stored as JPEG (quality 95) in data/interim/parcel2d.

Dataset v3 (--with-openimages) = v2 + Open Images "Box" images (openimages_boxes.py):
added after model D, trained on v2, missed close-up and dim-warehouse boxes. Open
Images keeps its own split (train / validation -> val / test). v2 stays as it was, so
model D remains reproducible.

Rejected: "box_conveyor" v2 by ws-006sc (CC BY 4.0): bottle packs in plastic trays, not
cardboard boxes, and only 140 unique frames (each exported 3x with augmentation).

Removed from training vs v1: synthetic copy-paste images and the pseudo-labels.

Output: data/processed/boxes_v2 (names {0: box}), reports/dataset_v2/{manifest,leak_check}.csv

Usage:
    uv run python -m conveyor_counter.prepare_dataset_v2                     # v2
    uv run python -m conveyor_counter.prepare_dataset_v2 --with-openimages   # v3
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import pandas as pd

from conveyor_counter import prepare_dataset as v1
from conveyor_counter.openimages_boxes import image_path, load_boxes
from conveyor_counter.paths import DATA_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from conveyor_counter.split import merge_linked_groups

NAMES = ("box",)
GLAMMA_DIR = RAW_DIR / "roboflow_extra" / "glamma"
GLAMMA_BOX_ID = 0  # data.yaml: ['Box', 'Hand', 'Person']
GLAMMA_RE = re.compile(r"_MP4-(\d+)_jpg")
GLAMMA_GAP = 30  # frames dropped on each side of a train/val/test boundary
PARCEL_DIR = RAW_DIR / "parcel2d" / "parcel2d_real"
PARCEL_JPG_DIR = DATA_DIR / "interim" / "parcel2d"


def read_class_boxes(label, keep_id: int, min_side: float) -> tuple[list[list[float]], int]:
    """Like v1.read_boxes, but only lines of class `keep_id` (other classes are ignored)."""
    lines = [ln for ln in label.read_text().splitlines() if ln.split()[:1] == [str(keep_id)]]
    boxes = [b for b in map(v1.parse_label_line, lines) if b is not None]
    kept = [b for b in boxes if min(b[2], b[3]) >= min_side]
    return kept, len(boxes) - len(kept)


def temporal_split(position: int, first: int, last: int, gap: int) -> str:
    """70/15/15 by time; '' = inside a boundary gap (discarded)."""
    span = last - first + 1
    cut1, cut2 = first + round(0.70 * span), first + round(0.85 * span)
    if position < cut1 - gap:
        return "train"
    if cut1 + gap <= position < cut2 - gap:
        return "val"
    if position >= cut2 + gap:
        return "test"
    return ""


def load_glamma() -> list[v1.Record]:
    records = []
    for image in sorted(GLAMMA_DIR.glob("*/images/*.jpg")):
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        boxes, dropped = read_class_boxes(label, GLAMMA_BOX_ID, v1.MIN_BOX_SIDE)
        frame = int(GLAMMA_RE.search(image.name).group(1))
        records.append(
            v1.Record(
                image, label, "glamma", image.parent.parent.name, "glamma", frame, boxes, dropped
            )
        )
    frames = [r.position for r in records]
    for r in records:
        r.split = temporal_split(r.position, min(frames), max(frames), GLAMMA_GAP)
        r.group = f"glamma_{r.split or 'gap'}"
    return records


def parcel_polygons() -> dict[str, list[list[float]]]:
    """Image stem (scene uuid) -> list of flat polygons in pixels, from both COCO files."""
    out: dict[str, list[list[float]]] = {}
    for split in ("test", "validation"):
        coco = json.loads((PARCEL_DIR / f"parcel2d_real_{split}.json").read_text())
        stem = {im["id"]: Path(im["file_path"]).parent.name for im in coco["images"]}
        for ann in coco["annotations"]:
            out.setdefault(stem[ann["image_id"]], []).extend(ann["segmentation"])
    return out


def load_parcel2d() -> list[v1.Record]:
    polygons = parcel_polygons()
    PARCEL_JPG_DIR.mkdir(parents=True, exist_ok=True)
    records, models = [], []
    for k, scene in enumerate(sorted(p for p in PARCEL_DIR.glob("*/*") if p.is_dir())):
        if scene.name not in polygons:
            continue
        jpg = PARCEL_JPG_DIR / f"{scene.name}.jpg"
        if not jpg.exists():
            cv2.imwrite(
                str(jpg), cv2.imread(str(scene / "00_rgb.png")), [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
        boxes = []
        for poly in polygons[scene.name]:
            xs, ys = poly[0::2], poly[1::2]
            x1, x2 = max(0, min(xs)) / 1280, min(1280, max(xs)) / 1280
            y1, y2 = max(0, min(ys)) / 960, min(960, max(ys)) / 960
            boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        rec = v1.Record(
            jpg, scene / "annotations.json", "parcel2d", scene.parent.name, "parcel2d", k, boxes
        )
        records.append(rec)
        models.append({m.stem for m in scene.glob("model_*.obj")})
    # images sharing a 3D model = the same physical parcel -> one group
    links = [(i, j) for i in range(len(records)) for j in range(i) if models[i] & models[j]]
    groups = merge_linked_groups([f"parcel_{r.position:03d}" for r in records], links)
    for r, g in zip(records, groups, strict=True):
        r.group = g
    return records


def load_openimages() -> list[v1.Record]:
    records = []
    for k, ((split, image_id), b) in enumerate(load_boxes().groupby(["split", "ImageID"])):
        boxes = [
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            for x1, x2, y1, y2 in b[["XMin", "XMax", "YMin", "YMax"]].itertuples(index=False)
        ]
        kept = [bx for bx in boxes if min(bx[2], bx[3]) >= v1.MIN_BOX_SIDE]
        path = image_path(split, image_id)
        rec = v1.Record(path, path, "openimages", split, "openimages", k, kept)
        rec.tiny_boxes_dropped = len(boxes) - len(kept)
        rec.group, rec.split = f"oi_{image_id}", split
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-openimages", action="store_true", help="build v3 instead of v2")
    version = "v3" if parser.parse_args().with_openimages else "v2"
    out_dir, report_dir = PROCESSED_DIR / f"boxes_{version}", REPORTS_DIR / f"dataset_{version}"

    old = v1.load_records(v1.SOURCES)
    v1.assign_groups(old)
    v1.mark_duplicates(old)
    v1.merge_groups_sharing_boxes(old)
    v1.assign_splits(old)

    glamma = load_glamma()
    # stationary-belt frames: same boxes in the same place as an earlier kept frame
    v1.mark_duplicates(glamma)
    for r in glamma:
        if r.duplicate_of:
            r.split = ""

    parcel = load_parcel2d()
    v1.merge_groups_sharing_boxes(parcel)
    for r, split in zip(
        parcel, v1.split_groups([r.group for r in parcel], v1.RATIOS, v1.SEED), strict=True
    ):
        r.split = split

    records = old + glamma + parcel
    if version == "v3":
        records += load_openimages()
    v1.write_dataset(records, out_dir, NAMES)
    # for train --data v2 / v3
    shutil.copy2(out_dir / "data.yaml", PROCESSED_DIR / f"data_{version}.yaml")

    manifest = pd.DataFrame(
        {
            "image": r.image.name,
            "source": r.source,
            "group": r.group,
            "position": r.position,
            "n_boxes": len(r.boxes),
            "duplicate_of": r.duplicate_of,
            "split": r.split or "removed",
        }
        for r in records
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(report_dir / "manifest.csv", index=False)
    kept = [(r, h) for r, h in v1.crop_hashes(records) if r.split]
    leaks = v1.leak_report(kept, "split")
    leaks.to_csv(report_dir / "leak_check.csv", index=False)

    kept_m = manifest[manifest.split != "removed"]
    print(pd.crosstab(kept_m["source"], kept_m["split"], margins=True))
    print(kept_m.groupby(["source", "split"])["n_boxes"].sum().unstack())
    print("removed:", manifest[manifest.split == "removed"].groupby("source").size().to_dict())
    print(leaks.to_string(index=False))


if __name__ == "__main__":
    main()
