"""Smoke test of the Streamlit app: every pre-processed example renders without errors."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conveyor_counter.demo_utils import load_samples

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "demo" / "app.py")
SAMPLES = load_samples(ROOT / "data" / "samples")


@pytest.mark.skipif(not SAMPLES, reason="no pre-processed examples in data/samples")
@pytest.mark.parametrize("index", range(len(SAMPLES)))
def test_example_renders(index: int) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select_index(index).run()
    assert not at.exception
    assert at.metric[0].label == "Contadas"
    assert int(at.metric[0].value) == SAMPLES[index].meta["contagem_modelo"]


def test_upload_mode_shows_uploader() -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Carregar um vídeo").run()
    assert not at.exception
