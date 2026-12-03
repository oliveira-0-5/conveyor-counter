"""Auto-label domain-video frames with an open-vocabulary "teacher" (Grounding DINO).

Idea (knowledge distillation): a large, slow model that understands text prompts
("cardboard box") labels frames from new environments; the small YOLO26n is then
trained on those labels and stays fast enough for CPU.

Why Grounding DINO: Apache-2.0, strong zero-shot localisation of everyday objects,
available in Hugging Face transformers (no extra build steps). It runs only here,
offline; the demo never loads it.

What is labelled: every FRAME_STEP-th frame of the first ADAPT_END (60 %) of each
domain video. The last 30 % stays untouched (reserved test frames), and the counting
videos are never used, so they remain a fair test.

Quality filters (teacher labels are noisy):
- score >= SCORE_MIN;
- the matched phrase must map to exactly one of our classes;
- drop boxes covering > MAX_AREA of the frame (usually the belt or the background)
  and boxes with a side < MIN_SIDE_PX;
- class-agnostic NMS: if two boxes overlap (IoU > NMS_IOU), keep the higher score, so
  one object never gets both "box" and "bag".

Usage (needs the optional teacher group):
    uv run --group teacher python -m conveyor_counter.autolabel
"""

import shutil
from collections.abc import Sequence

import cv2
import pandas as pd

from conveyor_counter.build_synthetic import write_yolo
from conveyor_counter.classes import CLASS_ID, CLASSES
from conveyor_counter.dedup import iou
from conveyor_counter.extract_domain_frames import ADAPT_END, short_id
from conveyor_counter.paths import DOMAIN_VIDEOS_DIR, PROCESSED_DIR, REPORTS_DIR
from conveyor_counter.synthetic import Box
from conveyor_counter.video import get_video_info, iter_frames

TEACHER = "IDEA-Research/grounding-dino-tiny"
# Prompt phrase -> our class. Grounding DINO expects lower-case phrases ending in ".".
PROMPTS: dict[str, str] = {
    "cardboard box": "box",
    "plastic bag": "bag",
    "backpack": "bag",
    "suitcase": "bag",
}
# Not prompted: "bottle". No domain video contains bottles, so every bottle the teacher
# returned in a first run (15) was a false positive (dark bags, machine parts).

# Excluded after visual review of a first run: in 10472351 (small boxes inside blue
# crates, heavy defocus) the teacher missed most boxes and labelled whole crates as
# boxes. Unlabelled objects teach the student "nothing here", so bad labels are not
# neutral; this video is left out rather than added with noise.
EXCLUDE_VIDEOS = {"10472351"}
FRAME_STEP = 3
SCORE_MIN = 0.35
TEXT_MIN = 0.25
MAX_AREA = 0.5
MIN_SIDE_PX = 12
NMS_IOU = 0.6

OUT_DIR = PROCESSED_DIR / "pseudo" / "train"


def map_phrase(phrase: str) -> str | None:
    """Teacher phrase -> our class, or None if it matches no class or several.

    Grounding DINO sometimes returns merged phrases ("cardboard box plastic bag");
    those are ambiguous, so they are dropped rather than guessed.
    """
    phrase = phrase.lower()
    matched = {cls for key, cls in PROMPTS.items() if key in phrase}
    if not matched:  # single-word fallbacks ("box", "bag")
        matched = {cls for key, cls in PROMPTS.items() if key.split()[-1] in phrase.split()}
    return matched.pop() if len(matched) == 1 else None


def filter_detections(
    boxes: Sequence[Box],
    scores: Sequence[float],
    classes: Sequence[str | None],
    width: int,
    height: int,
) -> list[tuple[int, Box]]:
    """Apply the quality filters above; returns [(class_id, box)] sorted by score."""
    candidates = []
    for box, score, cls in zip(boxes, scores, classes, strict=True):
        w, h = box[2] - box[0], box[3] - box[1]
        if cls is None or score < SCORE_MIN:
            continue
        if w * h > MAX_AREA * width * height or min(w, h) < MIN_SIDE_PX:
            continue
        candidates.append((score, CLASS_ID[cls], box))
    kept: list[tuple[int, Box]] = []
    for _, cid, box in sorted(candidates, key=lambda c: c[0], reverse=True):
        if all(iou(box, other) <= NMS_IOU for _, other in kept):
            kept.append((cid, box))
    return kept


def main() -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(TEACHER)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(TEACHER).to(device).eval()
    prompt = " ".join(f"{p}." for p in PROMPTS)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "images").mkdir(parents=True)
    (OUT_DIR / "labels").mkdir(parents=True)

    rows = []
    for video in sorted(DOMAIN_VIDEOS_DIR.glob("*.mp4")):
        vid = short_id(video.stem)
        if vid in EXCLUDE_VIDEOS:
            continue
        last = int(get_video_info(video).n_frames * ADAPT_END)
        for idx, frame in iter_frames(video, step=FRAME_STEP):
            if idx >= last:
                break
            h, w = frame.shape[:2]
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=SCORE_MIN,
                text_threshold=TEXT_MIN,
                target_sizes=[(h, w)],
            )[0]
            phrases = res["text_labels"] if "text_labels" in res else res["labels"]
            items = filter_detections(
                [tuple(b) for b in res["boxes"].cpu().tolist()],
                res["scores"].cpu().tolist(),
                [map_phrase(p) for p in phrases],
                w,
                h,
            )
            name = f"pseudo_{vid}_f{idx:05d}"
            cv2.imwrite(str(OUT_DIR / "images" / f"{name}.jpg"), frame)
            write_yolo(OUT_DIR / "labels" / f"{name}.txt", items, w, h)
            for cid, _ in items:
                rows.append({"video": vid, "frame": idx, "class": CLASSES[cid]})
            if not items:
                rows.append({"video": vid, "frame": idx, "class": "(none)"})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "dataset" / "pseudo_labels.csv", index=False)
    print(pd.crosstab(df["video"], df["class"], margins=True))
    print("frames:", df.groupby(["video", "frame"]).ngroups)


if __name__ == "__main__":
    main()
