"""Build the demo's pre-processed examples into data/samples/<name>/ (versioned in Git).

Each example: annotated.mp4 (H.264, small), events.csv, tracks.csv, positions.csv and
meta.json (title, source, licence, line, real count). Processed with the ONNX model the
demo uses, so the examples show exactly what the demo would produce.

No people appear in these videos (checked frame by frame), so no blurring is needed.

Usage (needs the 5-min clip: python -m conveyor_counter.synthetic_clips --demo):
    uv run python -m conveyor_counter.make_samples
"""

import json
import shutil
from pathlib import Path

from conveyor_counter.demo_utils import to_h264
from conveyor_counter.error_analysis import read_hand_counts
from conveyor_counter.paths import COUNTING_VIDEOS_DIR, MODELS_DIR, SAMPLES_DIR
from conveyor_counter.pipeline import LineConfig, load_line_config, process_video, video_id
from conveyor_counter.synthetic_clips import OUT_DIR as CLIPS_DIR
from conveyor_counter.video import get_video_info

DEMO_MODEL = MODELS_DIR / "yolo26n_pseudo.onnx"
TURNO = CLIPS_DIR / "demo" / "turno.mp4"

EXAMPLES = [
    {
        "name": "turno_sintetico",
        "video": TURNO,
        "order": 1,
        "titulo": "Turno sintético (5 min) com abrandamento e paragem",
        "descricao": (
            "Clip gerado neste projeto: recortes do conjunto de teste colados numa passadeira "
            "desenhada. Entre 120 s e 200 s a passadeira abranda para 20 % da velocidade; "
            "aos 240 s pára durante 6 s. Mostra os alertas e a carta de controlo."
        ),
        "fonte": "Gerado neste projeto (conveyor_counter.synthetic_clips)",
        "licenca": "AGPL-3.0, como o resto do projeto",
    },
    {
        "name": "pexels_332263",
        "video": next(COUNTING_VIDEOS_DIR.glob("332263*.mp4")),
        "order": 2,
        "titulo": "Animação 3D, passadeira em S (Pexels 332263)",
        "descricao": "Linha no troço reto de baixo. O modelo conta as 2 caixas que passam.",
        "fonte": "https://www.pexels.com/video/332263/",
        "licenca": "Licença Pexels",
    },
    {
        "name": "pexels_5370836",
        "video": next(COUNTING_VIDEOS_DIR.glob("5370836*.mp4")),
        "order": 3,
        "titulo": "Armazém real (Pexels 5370836): exemplo de limitação",
        "descricao": (
            "Passam 4 caixas de cartão e o modelo conta 2: as duas caixas pequenas não são "
            "detetadas (domain shift). Sacos e malas não são contados, como pretendido."
        ),
        "fonte": "https://www.pexels.com/video/5370836/",
        "licenca": "Licença Pexels",
    },
]


def line_for(video: Path) -> tuple[LineConfig, int | None]:
    gt_file = video.with_name(f"{video.stem}_gt.json")
    if gt_file.exists():
        gt = json.loads(gt_file.read_text())
        ln = gt["line"]
        line = LineConfig(tuple(ln["start"]), tuple(ln["end"]), tuple(ln["downstream"]))
        return line, len(gt["events"])
    vid = video_id(video)
    real = read_hand_counts().get(vid)
    return load_line_config(vid), int(real) if real is not None else None


def build(example: dict) -> None:
    out = SAMPLES_DIR / example["name"]
    tmp = out / "_raw"
    line, real = line_for(example["video"])
    res = process_video(example["video"], DEMO_MODEL, line, tmp, device="cpu")
    vid = video_id(example["video"])
    to_h264(tmp / f"{vid}_annotated.mp4", out / "annotated.mp4", max_width=960, crf=30)
    for kind in ("events", "tracks", "positions"):
        shutil.move(tmp / f"{vid}_{kind}.csv", out / f"{kind}.csv")
    shutil.rmtree(tmp)
    info = get_video_info(example["video"])
    meta = {k: v for k, v in example.items() if k not in ("video", "name")}
    meta |= {
        "fps": info.fps,
        "n_frames": info.n_frames,
        "duration_s": round(info.duration_s, 2),
        "linha": {"start": line.start, "end": line.end, "downstream": line.downstream},
        "classes_contadas": ["box"],
        "contagem_modelo": len(res.events),
        "contagem_real": real,
        "modelo": DEMO_MODEL.name,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    fps = res.processing_fps
    print(f"{example['name']}: {len(res.events)} counted (real {real}), {fps:.1f} fps")


def main() -> None:
    for example in EXAMPLES:
        build(example)


if __name__ == "__main__":
    main()
