"""Near-duplicate detection with a difference hash (dHash).

dHash: shrink the image to 9x8 grey pixels and record, for each row, whether each
pixel is brighter than its right neighbour -> 64 bits. Similar images give similar
bits, so the Hamming distance (number of differing bits) measures visual similarity.
It ignores resolution and small colour changes.

Caveat found in this dataset: with a fixed CCTV camera, a whole-frame hash is
dominated by the static background, so two frames with *different* boxes can be at
distance 2. We therefore hash box *crops* (leak check) and compare annotations
(duplicate removal) instead of hashing whole frames.

Alternatives: pHash (DCT-based, a bit more robust, same idea) or CNN embeddings
(more semantic, but "same scene, different box" would also look similar, which is
not what we want here). dHash is cheap, dependency-free and easy to explain.
"""

from collections.abc import Sequence

import cv2
import numpy as np

HASH_SIZE = 8


def dhash(image: np.ndarray, hash_size: int = HASH_SIZE) -> np.ndarray:
    """Return a boolean array of hash_size**2 bits for a BGR or grey image."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(grey, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hamming_matrix(hashes: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances for an (n, bits) boolean array -> (n, n) int array."""
    return (hashes[:, None, :] != hashes[None, :, :]).sum(axis=-1)


def yolo_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    """(cx, cy, w, h) normalised -> (x1, y1, x2, y2) normalised."""
    cx, cy, w, h = box
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_annotations(
    boxes_a: Sequence[Sequence[float]],
    boxes_b: Sequence[Sequence[float]],
    min_iou: float = 0.85,
) -> bool:
    """True if both images have the same number of boxes, matched 1:1 with IoU >= min_iou.

    With a fixed camera, identical box layouts mean the image content we care about
    (the boxes) is the same, even if a person in the background moved. This is a
    better duplicate test here than a whole-image hash, which is dominated by the
    static background. Boxes are YOLO (cx, cy, w, h); greedy matching is enough
    for the 1-4 boxes per image in this dataset.
    """
    if len(boxes_a) != len(boxes_b):
        return False
    remaining = [yolo_to_xyxy(b) for b in boxes_b]
    for box in (yolo_to_xyxy(b) for b in boxes_a):
        scores = [iou(box, other) for other in remaining]
        if not scores or max(scores) < min_iou:
            return False
        remaining.pop(scores.index(max(scores)))
    return True
