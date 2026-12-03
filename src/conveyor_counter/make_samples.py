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
from conveyor_counter.paths import (
    COUNTING_VIDEOS_DIR,
    DOMAIN_VIDEOS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    SAMPLES_DIR,
)
from conveyor_counter.pipeline import LineConfig, load_line_config, process_video, video_id
from conveyor_counter.synthetic_clips import OUT_DIR as CLIPS_DIR
from conveyor_counter.video import get_video_info

DEMO_MODEL = MODELS_DIR / "yolo26n_v3.onnx"
SOURCE_REPO = "https://github.com/oliveira-0-5/conveyor-counter"
TURNO = CLIPS_DIR / "demo" / "turno.mp4"

EXAMPLES = [
    {
        "name": "turno_sintetico",
        "video": TURNO,
        "order": 2,
        "titulo": "Turno sintético de 5 min",
        "descricao": (
            "Clip gerado neste projeto, com recortes do conjunto de teste: caixas reais "
            "(castanhas, brancas, impressas), caixas pretas recoloridas, resmas de papel, e "
            "sacos e garrafas que não devem ser contados. Entre 120 s e 200 s a passadeira "
            "abranda para 20 %; aos 240 s pára 6 s. O modelo conta 60 das 88 caixas (57 certas "
            "e 3 a mais): apanha cerca de 70 % das caixas reais e 64 % das pretas, mas só 1 de "
            "6 resmas. As caixas falhadas criam alertas «sem passagens» que não deviam existir; "
            "a paragem aos 240 s é detetada."
        ),
        "fonte_nome": "gerado neste projeto",
        "fonte": SOURCE_REPO,
        "licenca": "AGPL-3.0",
    },
    {
        "name": "pexels_5370836",
        "video": next(COUNTING_VIDEOS_DIR.glob("5370836*.mp4")),
        "order": 1,
        "titulo": "Armazém real",
        "descricao": (
            "Passam 4 caixas de cartão, sacos e uma embalagem de plástico. O modelo conta 4, "
            "mas não exatamente as certas: falha a caixa branca (≈10,5 s) e conta o saco "
            "desportivo (≈15,7 s). Os dois erros anulam-se no total."
        ),
        "fonte_nome": "Pexels 5370836",
        "fonte": "https://www.pexels.com/video/5370836/",
        "licenca": "Licença Pexels",
    },
    {
        "name": "pexels_5903898",
        "video": next(DOMAIN_VIDEOS_DIR.glob("5903898*.mp4")),
        "order": 3,
        "titulo": "Triagem de encomendas",
        "descricao": (
            "As 4 caixas de cartão são todas contadas. O modelo conta também 4 embalagens "
            "embrulhadas em plástico (azul, preto e branco), que pela regra deste projeto não "
            "são caixas: têm forma de caixa e o modelo não consegue ver o que está dentro."
        ),
        "fonte_nome": "Pexels 5903898",
        "fonte": "https://www.pexels.com/video/5903898/",
        "licenca": "Licença Pexels",
    },
    {
        "name": "pexels_332263",
        "video": next(COUNTING_VIDEOS_DIR.glob("332263*.mp4")),
        "order": 4,
        "titulo": "Animação 3D, passadeira em S",
        "descricao": "Linha no troço reto de baixo. O modelo conta as 2 caixas que passam.",
        "fonte_nome": "Pexels 332263",
        "fonte": "https://www.pexels.com/video/332263/",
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


def readme_gif(sample: str = "pexels_5370836", out: Path = FIGURES_DIR / "demo.gif") -> None:
    """README animation from a processed example: 6 fps, 480 px wide, 64-colour palette."""
    import subprocess

    import imageio_ffmpeg

    src = SAMPLES_DIR / sample / "annotated.mp4"
    filters = (
        "fps=6,scale=480:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:diff_mode=rectangle"
    )
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-filter_complex", filters, str(out)]  # fmt: skip
    subprocess.run(cmd, check=True)


def main() -> None:
    for old in SAMPLES_DIR.iterdir() if SAMPLES_DIR.exists() else []:
        if old.is_dir():  # generated: examples that were dropped must not linger
            shutil.rmtree(old)
    for example in EXAMPLES:
        build(example)
    readme_gif()


if __name__ == "__main__":
    main()
