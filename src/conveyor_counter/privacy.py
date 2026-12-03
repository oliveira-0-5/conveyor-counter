"""Blur people before any image is published (README, reports, demo).

Dataset 1 is CCTV footage of a factory with workers in view, so faces alone are not
enough: whole persons are blurred (body, clothing and gait can identify someone too).
People are found with the COCO-pretrained YOLO (it has a `person` class), at a LOW
confidence threshold and with padding: here a false alarm costs a blurred patch, a miss
costs someone's privacy, so recall matters more than precision.
"""

from collections.abc import Sequence

import cv2
import numpy as np
from ultralytics import YOLO

from conveyor_counter.paths import MODELS_DIR

PERSON_MODEL = MODELS_DIR / "yolo26s.pt"  # small > nano for recall; runs offline only
PERSON_CONF = 0.15
PAD = 0.15  # grow each box by 15 % per side


def blur_boxes(
    image: np.ndarray, boxes: Sequence[tuple[float, float, float, float]], pad: float = PAD
) -> np.ndarray:
    """Return a copy with each (padded) box pixelated and blurred beyond recognition."""
    out = image.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        xa, ya = max(0, int(x1 - px)), max(0, int(y1 - py))
        xb, yb = min(w, int(x2 + px)), min(h, int(y2 + py))
        if xb - xa < 2 or yb - ya < 2:
            continue
        roi = out[ya:yb, xa:xb]
        # pixelate to ~8 blocks across, then blur the blocks: no detail survives
        small = cv2.resize(roi, (8, max(1, round(8 * roi.shape[0] / roi.shape[1]))),
                           interpolation=cv2.INTER_AREA)  # fmt: skip
        roi = cv2.resize(small, (xb - xa, yb - ya), interpolation=cv2.INTER_NEAREST)
        k = max(3, (min(roi.shape[:2]) // 4) | 1)
        out[ya:yb, xa:xb] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


class Anonymizer:
    def __init__(self, model_path=PERSON_MODEL, conf: float = PERSON_CONF) -> None:
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.person_id = next(i for i, n in self.model.names.items() if n == "person")

    def people(self, image: np.ndarray) -> list[tuple[float, float, float, float]]:
        r = self.model.predict(
            image, conf=self.conf, classes=[self.person_id], imgsz=1280, verbose=False
        )[0]
        return [tuple(b) for b in r.boxes.xyxy.cpu().numpy().tolist()]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return blur_boxes(image, self.people(image))
