"""Stage 4: fine-tune a COCO-pretrained YOLO on our data.

Two experiments with identical settings, only the training data differs:
    A  --data real   real Roboflow images only
    B  --data mixed  real + synthetic copy-paste images (bag / bottle / box)
    C  --data pseudo B + domain-video frames auto-labelled by Grounding DINO
    D  --data v2     single class `box`, real images only: dataset 1 + 2 + Glamma +
                     Parcel2D (prepare_dataset_v2). Same settings as A-C.
    E  --data v3     D's data + Open Images "Box" photos (variety of scenes). Same
                     settings as D, so D vs E isolates the effect of the extra data.

Starting from COCO weights (transfer learning) instead of random init: the backbone
already knows edges, textures and shapes, so ~140 real images are enough to adapt
the head to our classes. From scratch would need far more data.

Augmentation (on the fly, every epoch sees new variants):
- Ultralytics built-ins: HSV colour/brightness, scale, translate, horizontal flip,
  mosaic (4 images in one: more objects per batch, varied context), small rotation.
- Albumentations extras: motion blur (moving belt), Gaussian blur (out of focus),
  JPEG compression (video artefacts). Ultralytics alone applies blur with p=0.01.

Usage:
    uv run python -m conveyor_counter.train --data real
    uv run python -m conveyor_counter.train --data mixed
"""

import argparse
import shutil

import albumentations as A
from ultralytics import YOLO

from conveyor_counter.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, REPORTS_DIR

SEED = 42
RUNS_DIR = PROJECT_ROOT / "runs" / "train"
# Curves and summary plots only: batch mosaics show factory workers (unblurred).
REPORT_FILES = (
    "results.csv",
    "results.png",
    "BoxPR_curve.png",
    "confusion_matrix_normalized.png",
)


def augmentations() -> list[A.BasicTransform]:
    return [
        A.MotionBlur(blur_limit=(3, 15), p=0.20),
        A.GaussianBlur(blur_limit=(3, 7), p=0.10),
        A.ImageCompression(quality_range=(40, 95), p=0.20),
    ]


def train(data: str, model_name: str, epochs: int, patience: int, batch: int) -> None:
    run_name = f"{model_name.removesuffix('.pt')}_{data}"
    model = YOLO(str(MODELS_DIR / model_name))
    model.train(
        data=str(PROCESSED_DIR / f"data_{data}.yaml"),
        epochs=epochs,
        patience=patience,  # stop if val mAP50-95 hasn't improved for this many epochs
        imgsz=640,
        batch=batch,
        seed=SEED,
        deterministic=True,
        workers=4,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        # augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,  # last epochs without mosaic: fine-tune on realistic full images
        augmentations=augmentations(),
    )

    run_dir = RUNS_DIR / run_name
    shutil.copy2(run_dir / "weights" / "best.pt", MODELS_DIR / f"{run_name}.pt")
    out = REPORTS_DIR / "training" / run_name
    out.mkdir(parents=True, exist_ok=True)
    for name in REPORT_FILES:
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, out / name)
    print(f"best weights -> models/{run_name}.pt, curves -> {out.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=("real", "mixed", "pseudo", "v2", "v3"), required=True)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train(args.data, args.model, args.epochs, args.patience, args.batch)


if __name__ == "__main__":
    main()
