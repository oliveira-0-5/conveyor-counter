"""Extract frames from the domain-shift videos for manual annotation.

Each video is cut in time into three parts:

    |------- adapt (first 60 %) -------|- gap 10 % -|---- test (last 30 %) ----|

- adapt: frames you may later add to training (domain adaptation curve).
- gap:   discarded, so the last adapt frame and the first test frame are not twins.
- test:  frames only ever used for evaluation.

This mirrors the real scenario: annotate a few frames from a new site, then judge the
model on *later* footage from that site. Frames are spread evenly inside each part
(not consecutive), so they differ as much as these short clips allow.

Usage:
    uv run python -m conveyor_counter.extract_domain_frames
"""

import argparse
import re

import cv2
import numpy as np
import pandas as pd

from conveyor_counter.paths import DOMAIN_VIDEOS_DIR, FRAMES_DIR, REPORTS_DIR
from conveyor_counter.video import get_video_info, iter_frames

ADAPT_END = 0.60
TEST_START = 0.70
OUT_DIR = FRAMES_DIR / "dominio"


def short_id(stem: str) -> str:
    """Short video id for file names.

    '5903898-hd_1920_1080_30fps' -> '5903898'
    'mixkit-parcels-...-20770-hd-ready' -> 'mixkit-20770'
    """
    if stem.startswith("mixkit"):
        return "mixkit-" + re.findall(r"\d{4,}", stem)[0]
    return stem.split("-")[0].split("_")[0]


def spread(start: int, stop: int, k: int) -> list[int]:
    """k frame indices evenly spread over [start, stop), each at the centre of its slot."""
    if k <= 0 or stop <= start:
        return []
    k = min(k, stop - start)
    edges = np.linspace(start, stop, k + 1)
    return sorted({int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:], strict=True)})


def select_frames(n_frames: int, n_adapt: int, n_test: int) -> dict[str, list[int]]:
    """Frame indices per role for a video with n_frames frames."""
    adapt_stop = int(n_frames * ADAPT_END)
    test_start = int(n_frames * TEST_START)
    return {
        "adapt": spread(0, adapt_stop, n_adapt),
        "test": spread(test_start, n_frames, n_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapt", type=int, default=15, help="adapt frames per video")
    parser.add_argument("--test", type=int, default=10, help="test frames per video")
    args = parser.parse_args()

    rows = []
    for video in sorted(DOMAIN_VIDEOS_DIR.glob("*.mp4")):
        vid = short_id(video.stem)
        info = get_video_info(video)
        roles = select_frames(info.n_frames, args.adapt, args.test)
        wanted = {idx: role for role, idxs in roles.items() for idx in idxs}
        for idx, frame in iter_frames(video):
            if idx in wanted:
                out = OUT_DIR / wanted[idx] / f"{vid}_f{idx:05d}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(
                    {
                        "video": vid,
                        "frame": idx,
                        "time_s": round(idx / info.fps, 2),
                        "role": wanted[idx],
                        "file": out.relative_to(FRAMES_DIR).as_posix(),
                    }
                )
    manifest = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "dataset" / "domain_frames.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_csv, index=False)
    print(manifest.groupby(["video", "role"]).size().unstack())


if __name__ == "__main__":
    main()
