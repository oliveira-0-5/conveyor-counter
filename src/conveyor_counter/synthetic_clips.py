"""Synthetic conveyor clips with exact ground truth, to test tracking + counting.

Real counting videos are few and short, so the counting logic is stress-tested here,
one difficulty per scenario. Objects are cut-outs from the TEST split (never seen by
the detector in training), pasted on a procedurally drawn belt whose slats move with
the belt, moving right -> left. Since we move the objects ourselves, the frame where
each box crosses the line is known exactly.

Scenarios: normal, encostadas (touching), distratores (bags/bottles mixed in),
paragens (belt stops), oclusao (pillar in front of the line), recuo (belt reverses).

What these clips do NOT measure: detector quality on real footage. Composited objects
on a drawn belt are easier/different than reality; that is measured on the real videos.

Usage:
    uv run python -m conveyor_counter.synthetic_clips
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from conveyor_counter.cutouts import CUTOUT_DIR
from conveyor_counter.paths import DATA_DIR
from conveyor_counter.synthetic import paste, resize_cutout

W, H, FPS = 1280, 720, 30
BELT_TOP, BELT_BOTTOM = 400, 620
LINE_X = 640
OUT_DIR = DATA_DIR / "synthetic_clips"


@dataclass
class Scenario:
    name: str
    duration_s: float = 40.0
    speed_px: float = 6.0  # belt speed, pixels per frame
    gap_px: tuple[int, int] = (120, 320)  # free space between consecutive objects
    distractor_share: float = 0.0  # share of bags/bottles among objects
    stops: list[tuple[float, float]] = field(default_factory=list)  # (start_s, length_s)
    reversals: list[tuple[float, float]] = field(default_factory=list)  # (start_s, length_s)
    slowdowns: list[tuple[float, float, float]] = field(default_factory=list)  # (+ factor)
    pillar: bool = False
    seed: int = 0


SCENARIOS = [
    Scenario("normal", seed=1),
    Scenario("encostadas", gap_px=(0, 12), speed_px=5.0, seed=2),
    Scenario("distratores", distractor_share=0.4, seed=3),
    Scenario("paragens", stops=[(10.0, 4.0), (25.0, 4.0)], seed=4),
    Scenario("oclusao", pillar=True, seed=5),
    Scenario("recuo", reversals=[(12.0, 1.0), (27.0, 1.0)], seed=6),
]
# Demo only (not part of the benchmark): a 5-min "shift" long enough for a c-chart,
# with a slowdown to 20 % speed and a short stop. Written to OUT_DIR / "demo".
DEMO_SCENARIO = Scenario(
    "turno",
    duration_s=300.0,
    distractor_share=0.15,
    slowdowns=[(120.0, 80.0, 0.2)],
    stops=[(240.0, 6.0)],
    seed=7,
)


def belt_velocity(s: Scenario, t: float) -> float:
    """Signed belt speed at time t: negative = towards the left (normal direction)."""
    if any(a <= t < a + d for a, d in s.stops):
        return 0.0
    if any(a <= t < a + d for a, d in s.reversals):
        return +s.speed_px
    factor = next((k for a, d, k in s.slowdowns if a <= t < a + d), 1.0)
    return -s.speed_px * factor


def draw_belt(offset: float) -> np.ndarray:
    """Floor, belt band with slats shifted by `offset` px, and side rails."""
    img = np.full((H, W, 3), (150, 155, 160), dtype=np.uint8)
    img[BELT_TOP:BELT_BOTTOM] = (60, 62, 66)
    slat = 40
    for x in range(-slat, W + slat, slat):
        xx = int((x + offset) % (W + slat)) - slat
        cv2.line(img, (xx, BELT_TOP), (xx, BELT_BOTTOM), (78, 80, 85), 3)
    cv2.rectangle(img, (0, BELT_TOP - 14), (W, BELT_TOP), (190, 192, 196), -1)
    cv2.rectangle(img, (0, BELT_BOTTOM), (W, BELT_BOTTOM + 18), (120, 122, 126), -1)
    return img


def load_pool(cls: str) -> list[tuple[str, np.ndarray]]:
    """(cut-out file stem, BGRA image) for every TEST cut-out of a class."""
    files = sorted((CUTOUT_DIR / "test" / cls).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No test cut-outs for {cls}: run conveyor_counter.cutouts")
    return [(f.stem, cv2.imread(str(f), cv2.IMREAD_UNCHANGED)) for f in files]


def cutout_kind(stem: str) -> str:
    """Box type from the cut-out name, for per-type recall (cutouts.py naming)."""
    if stem.endswith("_black"):
        return "preta (recolorida)"
    if stem.startswith("p2d_"):
        return "parcel2d (real)"
    if stem.startswith("rf_"):
        return "resma (dataset 1)"
    return "outra"


def render(s: Scenario, out_dir: Path = OUT_DIR) -> dict:
    rng = np.random.default_rng(s.seed)
    pools = {c: load_pool(c) for c in ("box", "bag", "bottle")}
    heights = {"box": (110, 170), "bag": (90, 150), "bottle": (90, 140)}
    n_frames = int(s.duration_s * FPS)

    # Spawn queue: objects enter at the right edge when there is room behind the last one.
    objects: list[dict] = []
    next_id = 0
    belt_offset = 0.0
    events: list[dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_dir / f"{s.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)
    )
    pending_gap = int(rng.integers(*s.gap_px)) if s.gap_px[1] > s.gap_px[0] else s.gap_px[0]

    for f in range(n_frames):
        t = f / FPS
        v = belt_velocity(s, t)
        belt_offset += v
        for o in objects:
            prev_cx = o["x"] + o["w"] / 2
            o["x"] += v
            cx = o["x"] + o["w"] / 2
            # ground truth: first forward crossing of the line by the object's centre
            if o["cls"] == "box" and not o["counted"] and prev_cx > LINE_X >= cx:
                o["counted"] = True
                events.append(
                    {
                        "frame": f,
                        "time_s": round(t, 3),
                        "object_id": o["id"],
                        "cutout": o["cutout"],
                        "kind": cutout_kind(o["cutout"]),
                    }
                )
        objects = [o for o in objects if o["x"] + o["w"] > -5 and o["x"] < W + 400]

        rightmost = max((o["x"] + o["w"] for o in objects), default=-1e9)
        if v < 0 and rightmost < W - pending_gap:
            is_distractor = rng.random() < s.distractor_share
            cls = str(rng.choice(["bag", "bottle"])) if is_distractor else "box"
            stem, rgba = pools[cls][rng.integers(len(pools[cls]))]
            rgba = resize_cutout(rgba, int(rng.integers(*heights[cls])))
            oh, ow = rgba.shape[:2]
            if ow < W // 3:  # skip absurdly wide cut-outs
                y = int(rng.integers(BELT_TOP + 60, BELT_BOTTOM - 10)) - oh
                objects.append(
                    {
                        "id": next_id,
                        "cls": cls,
                        "cutout": stem,
                        "rgba": rgba,
                        "x": float(W),
                        "y": max(0, y),
                        "w": ow,
                        "h": oh,
                        "counted": False,
                    }
                )
                next_id += 1
            lo, hi = s.gap_px
            pending_gap = int(rng.integers(lo, hi)) if hi > lo else lo

        frame = draw_belt(belt_offset)
        for o in sorted(objects, key=lambda o: o["y"] + o["h"]):  # far objects first
            x0, y0 = int(round(o["x"])), o["y"]
            # crop the part inside the frame (objects enter/leave at the edges)
            cx0, cx1 = max(0, -x0), min(o["w"], W - x0)
            if cx1 - cx0 < 2:
                continue
            frame, _ = paste(frame, o["rgba"][:, cx0:cx1], max(0, x0), y0)
        if s.pillar:
            cv2.rectangle(frame, (LINE_X + 30, 250), (LINE_X + 85, H), (40, 90, 160), -1)
        writer.write(frame)
    writer.release()

    gt = {
        "scenario": asdict(s),
        "fps": FPS,
        "n_frames": n_frames,
        "line": {
            "start": [LINE_X, BELT_TOP - 40],
            "end": [LINE_X, BELT_BOTTOM + 40],
            "downstream": [LINE_X - 300, (BELT_TOP + BELT_BOTTOM) // 2],
        },
        "events": events,
    }
    (out_dir / f"{s.name}_gt.json").write_text(json.dumps(gt, indent=1))
    return gt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="render the 5-min demo clip only")
    if parser.parse_args().demo:
        gt = render(DEMO_SCENARIO, OUT_DIR / "demo")
        print(f"turno: {len(gt['events'])} boxes crossed in {DEMO_SCENARIO.duration_s:.0f} s")
        return
    for s in SCENARIOS:
        gt = render(s)
        print(f"{s.name:12s} {len(gt['events']):3d} boxes crossed in {s.duration_s:.0f} s")


if __name__ == "__main__":
    main()
