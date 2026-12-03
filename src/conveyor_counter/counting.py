"""Line-crossing counter: counts each tracked object at most once, in one direction.

Why not supervision's LineZone: it counts every crossing in both directions, so a box
that crosses, slides back and crosses again is counted twice "in" and once "out".
On a conveyor we want "how many distinct boxes passed", so the rules are:

1. One count per track ID, ever (stops, reversals and jitter cannot add counts).
2. Only the configured direction counts; crossing backwards is ignored.
3. Hysteresis: the anchor point must stay MIN_FRAMES consecutive frames on the new side
   before the crossing is confirmed (detections jitter by a few pixels on the line).
4. Class by majority vote over the track's history: the detector sometimes flips
   between "box" and "bag" on the same object; a single frame must not decide.

What it cannot fix alone: if the tracker loses an object and gives it a NEW id on the
other side of the line, that crossing is invisible (no track saw both sides) -> a missed
count; if it re-acquires it with a new id *before* the line, it is counted once,
correctly. ByteTrack's lost-track buffer keeps ids through short occlusions to limit this.
"""

from collections import Counter
from dataclasses import dataclass, field

Point = tuple[float, float]


def side_of_line(p: Point, a: Point, b: Point) -> float:
    """Cross product of a->b and a->p: its sign says on which side of the line p is.

    The two sides are just "+" and "-" (0 = on the line). Which one is "left" depends on
    the axis convention (image y points down), so callers never reason about left/right:
    they give a point on the downstream side instead (see `direction_towards`).
    """
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def direction_towards(downstream: Point, a: Point, b: Point) -> int:
    """+1 / -1: the side of line a->b where `downstream` lies (where objects go)."""
    s = side_of_line(downstream, a, b)
    if s == 0:
        raise ValueError("downstream point lies on the line")
    return 1 if s > 0 else -1


@dataclass
class CrossingEvent:
    frame: int
    time_s: float
    track_id: int
    class_name: str


@dataclass
class _TrackState:
    confirmed_side: int = 0  # -1 / +1, 0 = unknown yet
    candidate_side: int = 0
    candidate_frames: int = 0
    counted: bool = False
    votes: Counter = field(default_factory=Counter)


class LineCounter:
    """Count objects whose anchor crosses the segment start->end towards `downstream`.

    `downstream` is any point on the side objects move to (e.g. a point past the line
    in the belt's direction). Crossings towards the other side are ignored.
    """

    def __init__(
        self,
        start: Point,
        end: Point,
        downstream: Point,
        min_frames: int = 3,
        count_classes: set[str] | None = None,
    ) -> None:
        self.start, self.end = start, end
        self.direction = direction_towards(downstream, start, end)
        self.min_frames = min_frames
        self.count_classes = count_classes  # None = count every class
        self.tracks: dict[int, _TrackState] = {}
        self.events: list[CrossingEvent] = []

    def _within_segment(self, p: Point) -> bool:
        """Project p on the line: only crossings between start and end count."""
        (ax, ay), (bx, by) = self.start, self.end
        dx, dy = bx - ax, by - ay
        t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
        return 0.0 <= t <= 1.0

    def update(
        self, frame: int, time_s: float, observations: list[tuple[int, Point, str]]
    ) -> list[CrossingEvent]:
        """Feed one frame of (track_id, anchor point, class name). Returns new events."""
        new: list[CrossingEvent] = []
        for track_id, point, class_name in observations:
            st = self.tracks.setdefault(track_id, _TrackState())
            st.votes[class_name] += 1
            s = side_of_line(point, self.start, self.end)
            side = 1 if s > 0 else -1 if s < 0 else 0
            if side == 0:
                continue
            if st.confirmed_side == 0:  # first sighting: just remember the side
                st.confirmed_side = side
                continue
            if side == st.confirmed_side:
                st.candidate_side, st.candidate_frames = 0, 0
                continue
            # on the other side: require min_frames consecutive frames there
            if side == st.candidate_side:
                st.candidate_frames += 1
            else:
                st.candidate_side, st.candidate_frames = side, 1
            if st.candidate_frames < self.min_frames:
                continue
            crossed_forward = side == self.direction
            st.confirmed_side, st.candidate_side, st.candidate_frames = side, 0, 0
            if not crossed_forward or st.counted or not self._within_segment(point):
                continue
            majority = st.votes.most_common(1)[0][0]
            st.counted = True  # one count per id, even if the class is not counted
            if self.count_classes is None or majority in self.count_classes:
                event = CrossingEvent(frame, time_s, track_id, majority)
                self.events.append(event)
                new.append(event)
        return new

    @property
    def count(self) -> int:
        return len(self.events)
