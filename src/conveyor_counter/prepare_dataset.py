"""Stage 3: merge source classes into `box`, remove duplicates, re-split without leakage.

Steps
1. Parse every image of both Roboflow exports (all original splits pooled).
2. Camera + position from the file name:
     frame_00466_jpg...           -> cam_a (dataset 1), frame number 466
     Screenshot-from-...-18-22-45 -> cam_b (dataset 1), time 18:22:45 (seconds)
     cnv_boxes_mp4-0013_jpg...    -> count (dataset 2), frame number 13
3. Groups: dataset 1 by time gaps (a gap > MAX_GAP starts a new "moment");
   dataset 2 by camera shot of the source video (COUNT_SHOTS, set by eye).
4. Duplicates: inside a group, drop an image whose boxes match an already kept image
   (same count, IoU >= 0.85 each). Fixed camera -> same boxes = same content.
   This also removes dataset 2's pre-made brightness copies (3 per frame).
5. Merge groups of the same camera that share a near-identical box crop (dHash): the
   same physical box can sit on a stopped belt across two time blocks.
6. Split whole groups ~70/15/15, separately per camera/source (stratified), seeded.
7. Write YOLO dataset (every source class -> `box`, id from classes.py) + manifest CSV.
8. Leak check: dHash of every box crop in val/test vs nearest train crop, for the
   original Roboflow split and for ours.

Usage:
    uv run python -m conveyor_counter.prepare_dataset
"""

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from conveyor_counter.classes import CLASS_ID, CLASSES
from conveyor_counter.dedup import dhash, hamming_matrix, same_annotations, yolo_to_xyxy
from conveyor_counter.paths import PROCESSED_DIR, REPORTS_DIR, ROBOFLOW2_DIR, ROBOFLOW_DIR
from conveyor_counter.split import gap_groups, merge_linked_groups, split_groups

SEED = 42
RATIOS = (0.70, 0.15, 0.15)
MAX_GAP = {"cam_a": 30, "cam_b": 30}  # camera A: frames (~1 s); camera B: seconds
DUP_MIN_IOU = 0.85
LEAK_MAX_DIST = 6  # crop hashes this close are treated as "the same box seen again"
# Boxes with a side under 0.5 % of the image (~10 px at 1080p) are annotation slips
# (stray clicks found in dataset 2), not real objects.
MIN_BOX_SIDE = 0.005

SOURCES = {"box_conveyor": ROBOFLOW_DIR, "count": ROBOFLOW2_DIR}

# Dataset 2 comes from one edited video with several camera shots. Automatic cut
# detection (frame-to-frame dHash jumps) was unreliable on 27 frames: within-shot
# jumps reached 79 while a return to an earlier angle scored 118. Shots were set by
# eye; frames 2-9 and 17-27 share one camera angle, so they form one group.
COUNT_SHOTS = {
    "count_shot_a": [*range(2, 13), *range(17, 28)],  # double belt with metal guide
    "count_shot_b": list(range(13, 17)),  # narrow belt, top view
    "count_shot_c": list(range(28, 36)),  # top view, two belts
    "count_shot_d": list(range(36, 40)),  # moving camera near the floor
}

OUT_DIR = PROCESSED_DIR / "boxes"
REPORT_DIR = REPORTS_DIR / "dataset"
ORIG_SPLIT_NAMES = {"train": "train", "valid": "val", "test": "test"}

FRAME_RE = re.compile(r"^frame_(\d+)_")
SHOT_RE = re.compile(r"(\d{2})-(\d{2})-(\d{2})_png")
COUNT_RE = re.compile(r"^cnv_boxes_mp4-(\d+)_jpg")


@dataclass
class Record:
    image: Path
    label: Path
    source: str
    orig_split: str
    camera: str
    position: int
    boxes: list[list[float]] = field(default_factory=list)  # YOLO cx, cy, w, h
    tiny_boxes_dropped: int = 0
    group: str = ""
    duplicate_of: str = ""
    split: str = ""


def parse_position(name: str) -> tuple[str, int]:
    """File name -> (camera, position). Raises if the name matches no known pattern."""
    if m := FRAME_RE.match(name):
        return "cam_a", int(m.group(1))
    if m := SHOT_RE.search(name):
        h, mi, s = (int(x) for x in m.groups())
        return "cam_b", h * 3600 + mi * 60 + s
    if m := COUNT_RE.match(name):
        return "count", int(m.group(1))
    raise ValueError(f"Unknown file name pattern: {name}")


def parse_label_line(line: str) -> list[float] | None:
    """One YOLO label line -> box (cx, cy, w, h), dropping the class id.

    This export mixes two formats:
      box:     class cx cy w h                 (5 values)
      polygon: class x1 y1 x2 y2 ... xn yn     (odd count >= 7, segmentation)
    A polygon becomes its tight axis-aligned bounding box, which is what a detector
    is trained on.
    """
    parts = line.split()
    if len(parts) == 5:
        return [float(v) for v in parts[1:]]
    if len(parts) >= 7 and len(parts) % 2 == 1:
        xy = np.array(parts[1:], dtype=float).reshape(-1, 2)
        (x1, y1), (x2, y2) = xy.min(axis=0).clip(0, 1), xy.max(axis=0).clip(0, 1)
        return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    if parts:
        raise ValueError(f"Malformed label line: {line!r}")
    return None


def read_boxes(label: Path, min_side: float = 0.0) -> tuple[list[list[float]], int]:
    """Read a YOLO label file -> (boxes, number of boxes dropped as too small).

    All source classes become the single class `box`.
    """
    boxes = [b for b in map(parse_label_line, label.read_text().splitlines()) if b is not None]
    kept = [b for b in boxes if min(b[2], b[3]) >= min_side]
    return kept, len(boxes) - len(kept)


def load_records(sources: dict[str, Path]) -> list[Record]:
    records = []
    for source, root in sources.items():
        for orig_dir, orig_name in ORIG_SPLIT_NAMES.items():
            for image in sorted((root / orig_dir / "images").glob("*.jpg")):
                label = root / orig_dir / "labels" / f"{image.stem}.txt"
                camera, position = parse_position(image.name)
                boxes, dropped = read_boxes(label, MIN_BOX_SIDE)
                records.append(
                    Record(image, label, source, orig_name, camera, position, boxes, dropped)
                )
    return records


def assign_groups(records: list[Record]) -> None:
    shot_of = {frame: shot for shot, frames in COUNT_SHOTS.items() for frame in frames}
    for r in records:
        if r.camera == "count":
            r.group = shot_of[r.position]  # KeyError = a frame not covered by COUNT_SHOTS
    for camera, max_gap in MAX_GAP.items():
        recs = [r for r in records if r.camera == camera]
        for rec, gid in zip(recs, gap_groups([r.position for r in recs], max_gap), strict=True):
            rec.group = f"{camera}_g{gid:02d}"


def mark_duplicates(records: list[Record]) -> None:
    """Within each group, in time order, mark images whose boxes match a kept image."""
    by_group: dict[str, list[Record]] = {}
    for r in records:
        by_group.setdefault(r.group, []).append(r)
    for recs in by_group.values():
        kept: list[Record] = []
        for r in sorted(recs, key=lambda r: r.position):
            twin = next((k for k in kept if same_annotations(r.boxes, k.boxes, DUP_MIN_IOU)), None)
            if twin is None:
                kept.append(r)
            else:
                r.duplicate_of = twin.image.name


def merge_groups_sharing_boxes(records: list[Record]) -> list[tuple[str, str]]:
    """Merge same-camera groups that contain a near-identical box crop. Returns merges done."""
    kept = [r for r in records if not r.duplicate_of]
    hashed = crop_hashes(kept)
    owner = [kept.index(r) for r, _ in hashed]
    dist = hamming_matrix(np.array([h for _, h in hashed]))
    links = []
    for a, b in zip(*np.where(np.triu(dist <= LEAK_MAX_DIST, k=1)), strict=True):
        ra, rb = kept[owner[a]], kept[owner[b]]
        if ra.camera == rb.camera and ra.group != rb.group:
            links.append((owner[a], owner[b]))
    merged = merge_linked_groups([r.group for r in kept], links)
    changes = sorted({(r.group, m) for r, m in zip(kept, merged, strict=True) if r.group != m})
    new_name = dict(changes)
    for r in records:  # duplicates follow their group too
        r.group = new_name.get(r.group, r.group)
    return changes


def assign_splits(records: list[Record]) -> None:
    """Stratified by camera: each camera's groups are split on their own."""
    for camera in sorted({r.camera for r in records}):
        recs = [r for r in records if r.camera == camera and not r.duplicate_of]
        splits = split_groups([r.group for r in recs], RATIOS, SEED)
        for rec, split in zip(recs, splits, strict=True):
            rec.split = split


def write_dataset(records: list[Record], out_dir: Path, names: tuple[str, ...] = CLASSES) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)  # generated folder: always rebuilt from raw data
    for r in records:
        if not r.split:
            continue
        img_dir, lab_dir = out_dir / r.split / "images", out_dir / r.split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.image, img_dir / r.image.name)
        lines = [f"{CLASS_ID['box']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in r.boxes]
        (lab_dir / f"{r.image.stem}.txt").write_text("\n".join(lines) + "\n")
    data = {
        "path": str(out_dir.resolve()),  # absolute: Ultralytics resolves relative paths elsewhere
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": dict(enumerate(names)),
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def crop_hashes(records: list[Record]) -> list[tuple[Record, np.ndarray]]:
    """dHash of every annotated box crop."""
    out = []
    for r in records:
        img = cv2.imread(str(r.image))
        h, w = img.shape[:2]
        for box in r.boxes:
            x1, y1, x2, y2 = yolo_to_xyxy(box)
            crop = img[max(0, int(y1 * h)) : int(y2 * h), max(0, int(x1 * w)) : int(x2 * w)]
            if crop.size:
                out.append((r, dhash(crop)))
    return out


def leak_report(hashed: list[tuple[Record, np.ndarray]], split_attr: str) -> pd.DataFrame:
    """For each val/test crop: distance to the nearest train crop under a given split."""
    splits = np.array([getattr(r, split_attr) for r, _ in hashed])
    dist = hamming_matrix(np.array([h for _, h in hashed]))
    rows = []
    for s in ("val", "test"):
        src, ref = np.where(splits == s)[0], np.where(splits == "train")[0]
        nearest = dist[np.ix_(src, ref)].min(axis=1)
        rows.append(
            {
                "split_scheme": split_attr,
                "subset": s,
                "crops": len(src),
                f"near_dup_train_crop(<= {LEAK_MAX_DIST})": int((nearest <= LEAK_MAX_DIST).sum()),
                "median_nearest_dist": float(np.median(nearest)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    records = load_records(SOURCES)
    assign_groups(records)
    mark_duplicates(records)
    merges = merge_groups_sharing_boxes(records)
    assign_splits(records)
    write_dataset(records, OUT_DIR)

    manifest = pd.DataFrame(
        {
            "image": r.image.name,
            "source": r.source,
            "camera": r.camera,
            "position": r.position,
            "group": r.group,
            "n_boxes": len(r.boxes),
            "tiny_boxes_dropped": r.tiny_boxes_dropped,
            "orig_split": r.orig_split,
            "duplicate_of": r.duplicate_of,
            "split": r.split or "removed",
        }
        for r in records
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(REPORT_DIR / "manifest.csv", index=False)

    kept = [r for r in records if r.split]
    hashed_all = crop_hashes(records)
    hashed_kept = [(r, h) for r, h in hashed_all if r.split]
    leaks = pd.concat([leak_report(hashed_all, "orig_split"), leak_report(hashed_kept, "split")])
    leaks.to_csv(REPORT_DIR / "leak_check.csv", index=False)

    print(f"images: {len(records)}  duplicates removed: {len(records) - len(kept)}")
    print("groups merged (shared box):", merges or "none")
    print("tiny boxes dropped:", int(manifest["tiny_boxes_dropped"].sum()))
    print(pd.crosstab(manifest["camera"], manifest["split"], margins=True))
    groups = manifest[manifest.split != "removed"].groupby("split")["group"].unique()
    print(groups.apply(lambda g: ", ".join(sorted(g))).to_string())
    print(leaks.to_string(index=False))


if __name__ == "__main__":
    main()
