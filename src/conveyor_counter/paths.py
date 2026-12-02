"""Central place for project paths, so no module hard-codes its own."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
ROBOFLOW_DIR: Path = RAW_DIR / "roboflow"  # box_conveyor (paper factory CCTV)
ROBOFLOW2_DIR: Path = RAW_DIR / "roboflow2"  # count (white boxes, promo video)
COUNTING_VIDEOS_DIR: Path = RAW_DIR / "videos" / "contagem"
DOMAIN_VIDEOS_DIR: Path = RAW_DIR / "videos" / "dominio"
GROUND_TRUTH_COUNTS: Path = RAW_DIR / "videos" / "contagens.csv"

FRAMES_DIR: Path = DATA_DIR / "frames"
LABELS_DIR: Path = DATA_DIR / "labels"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SAMPLES_DIR: Path = DATA_DIR / "samples"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
