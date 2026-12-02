from pathlib import Path

import cv2
import numpy as np
import pytest

from conveyor_counter.video import get_video_info, iter_frames


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    """10-frame 64x48 video; each frame's pixel value encodes its index."""
    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
    writer.release()
    return path


def test_video_info(tiny_video: Path) -> None:
    info = get_video_info(tiny_video)
    assert (info.width, info.height, info.n_frames) == (64, 48, 10)
    assert info.duration_s == pytest.approx(1.0)


def test_iter_frames_step(tiny_video: Path) -> None:
    assert [i for i, _ in iter_frames(tiny_video, step=3)] == [0, 3, 6, 9]


def test_iter_frames_rejects_bad_step(tiny_video: Path) -> None:
    with pytest.raises(ValueError):
        next(iter_frames(tiny_video, step=0))


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_video_info(tmp_path / "nope.mp4")
