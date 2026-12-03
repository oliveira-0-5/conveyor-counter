"""Counting evaluation: total-count error and event-level matching.

Totals can hide errors: one missed box plus one double count gives a "perfect" total.
So each predicted crossing is matched to a ground-truth crossing at most `tol_s`
seconds away, one-to-one (closest pairs first):
- matched prediction  = true positive
- unmatched prediction = false positive (ghost or duplicate count)
- unmatched ground truth = false negative (missed box)
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CountScore:
    gt: int
    pred: int
    tp: int
    fp: int
    fn: int

    @property
    def abs_error(self) -> int:
        return abs(self.pred - self.gt)

    @property
    def pct_error(self) -> float:
        return 100.0 * self.abs_error / self.gt if self.gt else float("nan")

    @property
    def precision(self) -> float:
        return self.tp / self.pred if self.pred else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / self.gt if self.gt else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if self.pred and self.gt and (p + r) else 0.0


def match_events(
    gt_times: Sequence[float], pred_times: Sequence[float], tol_s: float
) -> CountScore:
    """Greedy one-to-one matching by smallest time difference, within tol_s."""
    pairs = sorted(
        (abs(g - p), i, j)
        for i, g in enumerate(gt_times)
        for j, p in enumerate(pred_times)
        if abs(g - p) <= tol_s
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for _, i, j in pairs:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
    tp = len(used_gt)
    return CountScore(len(gt_times), len(pred_times), tp, len(pred_times) - tp, len(gt_times) - tp)
