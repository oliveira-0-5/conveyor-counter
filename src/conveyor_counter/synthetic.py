"""Copy-paste compositing: paste object cut-outs (BGRA) onto background images.

Used for two things:
- training data: bags/bottles/boxes pasted on real Roboflow images (multi-class);
- (stage 5) synthetic counting clips with exact ground truth.

Realism tricks, each cheap and each addressing a known shortcut a detector can learn:
- feathered alpha: hard cut-out edges are an easy "this was pasted" signal;
- brightness matching: a pasted object much brighter/darker than the scene stands out;
- soft drop shadow: real objects on a belt cast one; floating objects look pasted.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from conveyor_counter.dedup import iou

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Cutout:
    """An object with a transparency mask. `rgba` is BGRA uint8 (OpenCV channel order)."""

    rgba: np.ndarray
    class_name: str
    source: str  # where it came from, for traceability (e.g. "coco:123456:7")


def cutout_from_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Crop `image` to the mask's bounding box and return it as BGRA (mask -> alpha)."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty mask")
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2BGRA)
    rgba[..., 3] = np.where(mask[y1:y2, x1:x2] > 0, 255, 0).astype(np.uint8)
    return rgba


def polygon_mask(polygons: Sequence[np.ndarray], height: int, width: int) -> np.ndarray:
    """Rasterise polygons given as (n, 2) arrays of pixel coordinates into a uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(p).astype(np.int32) for p in polygons], 255)
    return mask


def resize_cutout(rgba: np.ndarray, target_height: int) -> np.ndarray:
    scale = target_height / rgba.shape[0]
    width = max(1, round(rgba.shape[1] * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(rgba, (width, max(1, target_height)), interpolation=interp)


RECOLOURS = {"black": 45.0}  # target mean brightness (V, 0-255); white boxes exist for real


def recolour(rgba: np.ndarray, tone: str) -> np.ndarray:
    """Turn a cardboard cut-out into a black box, keeping its texture.

    Saturation is cut to 15 % (cardboard brown -> near grey) and brightness is shifted
    to the target mean with contrast halved, so tape, print and edges stay visible but
    do not clip. Parcel2D has real brown and white boxes but no black ones; this is a
    documented approximation, used only for the synthetic test clips.
    """
    target = RECOLOURS[tone]
    hsv = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2HSV).astype(np.float32)
    opaque = rgba[..., 3] > 0
    v = hsv[..., 2]
    mean = float(v[opaque].mean()) if opaque.any() else float(v.mean())
    contrast = 0.5
    hsv[..., 1] *= 0.15
    hsv[..., 2] = np.clip(target + (v - mean) * contrast, 0, 255)
    out = rgba.copy()
    out[..., :3] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def match_brightness(rgba: np.ndarray, reference: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Move the object's mean brightness `strength` of the way towards the reference patch."""
    out = rgba.copy()
    opaque = rgba[..., 3] > 0
    if not opaque.any():
        return out
    obj_mean = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY)[opaque].mean()
    ref_mean = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).mean()
    gain = 1 + strength * (ref_mean / max(obj_mean, 1.0) - 1)
    out[..., :3] = np.clip(rgba[..., :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


def paste(
    background: np.ndarray,
    rgba: np.ndarray,
    x: int,
    y: int,
    feather_px: int = 2,
    shadow: bool = True,
) -> tuple[np.ndarray, Box]:
    """Alpha-blend `rgba` onto a copy of `background` with its top-left corner at (x, y).

    The object must fit entirely inside the background (callers choose valid positions).
    Returns the new image and the pasted object's tight box (from its alpha, not its
    canvas, so transparent margins don't inflate the label).
    """
    h, w = rgba.shape[:2]
    bh, bw = background.shape[:2]
    if x < 0 or y < 0 or x + w > bw or y + h > bh:
        raise ValueError("cut-out does not fit at this position")

    alpha = rgba[..., 3].astype(np.float32) / 255.0
    if feather_px > 0:
        k = 2 * feather_px + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0) * (alpha > 0)  # soften inside edge only

    out = background.copy()
    if shadow:
        # Soft dark copy of the silhouette, offset down-right, under the object. Computed
        # only in a region of interest around the object (blurring the whole frame for
        # every object was the bottleneck when rendering video clips).
        off = max(2, h // 25)
        sigma = max(1.0, h / 30)
        pad = int(3 * sigma) + 1
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(bw, x + w + off + pad), min(bh, y + h + off + pad)
        sh = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.float32)
        sy, sx = y + off - ry1, x + off - rx1  # shadow's top-left inside the ROI
        sh_h, sh_w = min(h, sh.shape[0] - sy), min(w, sh.shape[1] - sx)
        if sh_h > 0 and sh_w > 0:  # may be fully clipped at the frame's bottom/right edge
            sh[sy : sy + sh_h, sx : sx + sh_w] = alpha[:sh_h, :sh_w]
        sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=sigma)
        roi = out[ry1:ry2, rx1:rx2].astype(np.float32) * (1 - 0.35 * sh[..., None])
        out[ry1:ry2, rx1:rx2] = roi.astype(np.uint8)

    a = alpha[..., None]
    region = out[y : y + h, x : x + w].astype(np.float32)
    blended = region * (1 - a) + rgba[..., :3].astype(np.float32) * a
    out[y : y + h, x : x + w] = blended.astype(np.uint8)

    ys, xs = np.where(rgba[..., 3] > 0)
    box: Box = (
        float(x + xs.min()),
        float(y + ys.min()),
        float(x + xs.max() + 1),
        float(y + ys.max() + 1),
    )
    return out, box


def find_free_spot(
    canvas_hw: tuple[int, int],
    object_hw: tuple[int, int],
    occupied: Sequence[Box],
    rng: np.random.Generator,
    y_range: tuple[int, int] | None = None,
    max_iou: float = 0.05,
    attempts: int = 50,
) -> tuple[int, int] | None:
    """Random top-left (x, y) where the object fits and barely overlaps `occupied` boxes.

    `y_range` limits where the object's top edge may go (e.g. the band where real boxes
    sit, so objects land on the belt rather than on the ceiling). None = anywhere.
    """
    ch, cw = canvas_hw
    oh, ow = object_hw
    if oh > ch or ow > cw:
        return None
    lo, hi = y_range if y_range else (0, ch - oh)
    lo, hi = max(0, lo), min(ch - oh, hi)
    if hi < lo:
        return None
    for _ in range(attempts):
        x = int(rng.integers(0, cw - ow + 1))
        y = int(rng.integers(lo, hi + 1))
        cand: Box = (x, y, x + ow, y + oh)
        if all(iou(cand, b) <= max_iou for b in occupied):
            return x, y
    return None
