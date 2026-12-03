"""Stage 6: CPU speed vs accuracy of model C in four formats.

Formats (all at 640 px):
- PyTorch FP32   the trained .pt, as is;
- ONNX FP32      ONNX Runtime, the portable choice (runs on any CPU and in the demo);
- OpenVINO FP32  Intel's runtime, optimised for Intel CPUs (the test machine has one);
- OpenVINO INT8  post-training quantisation with NNCF, calibrated on the validation
                 images (never the test set): 4x smaller weights, faster integer maths,
                 at the risk of some accuracy.

Speed: median latency per 1080p frame through Ultralytics' predict (pre-processing,
inference and post-processing, as the pipeline uses it), after a warm-up, on frames held
in memory (no disk or video decoding). Then the full pipeline (detect + track + count,
no video writing) on the 5370836 video, which also checks that the count is unchanged.
Accuracy: mAP50-95 on the real and synthetic test sets (evaluate.py), on the CPU.

Exports need the optional group:  uv run --group export python -m conveyor_counter.cpu_benchmark
"""

import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

from conveyor_counter.evaluate import EVAL_DIR, SPLITS, load_split, mean_ap, predict
from conveyor_counter.paths import COUNTING_VIDEOS_DIR, MODELS_DIR, PROCESSED_DIR
from conveyor_counter.pipeline import load_line_config, process_video, video_id
from conveyor_counter.video import iter_frames

SOURCE = MODELS_DIR / "yolo26n_pseudo.pt"
FORMATS = {
    "PyTorch FP32": SOURCE,
    "ONNX FP32": MODELS_DIR / "yolo26n_pseudo.onnx",
    "OpenVINO FP32": MODELS_DIR / "yolo26n_pseudo_openvino_model",
    "OpenVINO INT8": MODELS_DIR / "yolo26n_pseudo_int8_openvino_model",
}
BENCH_VIDEO = next(COUNTING_VIDEOS_DIR.glob("5370836*.mp4"))
N_FRAMES, N_WARMUP = 100, 10


def sanitize_onnx(path: Path) -> None:
    """Drop the absolute training-data path Ultralytics writes into the ONNX metadata.

    The ONNX model is versioned (the demo needs it) and the path contains the local
    username; only the file name of the data config is kept.
    """
    import onnx  # only needed here; part of the main dependencies

    model = onnx.load(str(path))
    for prop in model.metadata_props:
        if prop.key == "description" and " trained on " in prop.value:
            head, data = prop.value.split(" trained on ", 1)
            prop.value = f"{head} trained on {Path(data.replace(chr(92), '/')).name}"
    onnx.save(model, str(path))


def export_missing() -> None:
    """Create the exported models if they are not there yet (needs the export group)."""
    if not FORMATS["ONNX FP32"].exists():
        YOLO(str(SOURCE)).export(format="onnx", imgsz=640, simplify=True)
        sanitize_onnx(FORMATS["ONNX FP32"])
    if not FORMATS["OpenVINO FP32"].exists():
        YOLO(str(SOURCE)).export(format="openvino", imgsz=640)
    if not FORMATS["OpenVINO INT8"].exists():
        YOLO(str(SOURCE)).export(
            format="openvino", imgsz=640, int8=True, data=str(PROCESSED_DIR / "data_pseudo.yaml")
        )


def size_mb(path: Path) -> float:
    files = [path] if path.is_file() else list(path.rglob("*"))
    return sum(f.stat().st_size for f in files if f.is_file()) / 1e6


def latency_ms(model: YOLO, frames: list[np.ndarray]) -> tuple[float, float]:
    """Median and 90th-percentile wall time per frame, in ms."""
    for f in frames[:N_WARMUP]:
        model.predict(f, imgsz=640, device="cpu", verbose=False)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        model.predict(f, imgsz=640, device="cpu", verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), float(np.percentile(times, 90))


def run() -> pd.DataFrame:
    export_missing()
    frames = [f for _, f in iter_frames(BENCH_VIDEO, step=1)][:N_FRAMES]
    tests = {k: load_split(SPLITS[k]) for k in ("real_test", "syn_test")}
    vid = video_id(BENCH_VIDEO)
    line = load_line_config(vid)
    rows = []
    for name, path in FORMATS.items():
        model = YOLO(str(path), task="detect")
        med, p90 = latency_ms(model, frames)
        row = {
            "formato": name,
            "tamanho_mb": round(size_mb(path), 1),
            "latencia_mediana_ms": round(med, 1),
            "latencia_p90_ms": round(p90, 1),
            "fps_detecao": round(1000 / med, 1),
        }
        for split, samples in tests.items():
            preds = predict(model, samples, device="cpu")
            res = mean_ap(preds, [s.target for s in samples])
            row[f"map50_95_{split}"] = round(res.map50_95, 3)
        res = process_video(
            BENCH_VIDEO,
            path,
            line,
            EVAL_DIR / "cpu_pipeline" / name.replace(" ", "_"),
            write_video=False,
            device="cpu",
        )
        row["fps_pipeline"] = round(res.processing_fps, 1)
        row["contagem_5370836"] = len(res.events)
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / "cpu_benchmark.csv", index=False)
    (EVAL_DIR / "cpu_benchmark_machine.txt").write_text(
        f"CPU: {platform.processor()} | logical cores: {os.cpu_count()} | "
        f"OS: {platform.system()} {platform.release()} | runtime threads: library defaults\n"
    )
    return df


if __name__ == "__main__":
    print(run().to_string())
