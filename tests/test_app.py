"""Smoke test of the Streamlit app: every pre-processed example renders without errors."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conveyor_counter.demo_utils import load_samples

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "demo" / "app.py")
SAMPLES = load_samples(ROOT / "data" / "samples")


def count_shown(at: AppTest) -> int:
    card = next(m.value for m in at.markdown if "count-card" in m.value)
    return int(card.split('class="value">')[1].split("<")[0])


@pytest.mark.skipif(not SAMPLES, reason="no pre-processed examples in data/samples")
@pytest.mark.parametrize("index", range(len(SAMPLES)))
def test_example_renders(index: int) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button_group(key="example").set_value(SAMPLES[index].meta["titulo"]).run()
    assert not at.exception
    assert count_shown(at) == SAMPLES[index].meta["contagem_modelo"]


def test_upload_and_about_tabs_render() -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()  # every tab is rendered
    assert not at.exception
    assert len(at.tabs) >= 3
    assert at.get("file_uploader")  # the toggle for a manual line only shows after upload
    assert any("câmara parada" in c.value for c in at.caption)
    assert any("Limitações" in m.value for m in at.markdown)
