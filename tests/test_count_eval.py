import math

from conveyor_counter.count_eval import match_events


def test_perfect_match() -> None:
    s = match_events([1.0, 2.0, 3.0], [1.1, 2.0, 2.9], tol_s=0.5)
    assert (s.tp, s.fp, s.fn, s.abs_error) == (3, 0, 0, 0)
    assert s.f1 == 1.0


def test_correct_total_can_hide_errors() -> None:
    # one box missed at 5 s, one ghost count at 9 s: total is right, events are not
    s = match_events([1.0, 5.0], [1.0, 9.0], tol_s=0.5)
    assert s.abs_error == 0
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)


def test_double_count_is_a_false_positive() -> None:
    s = match_events([1.0], [1.0, 1.2], tol_s=0.5)
    assert (s.tp, s.fp, s.fn) == (1, 1, 0)


def test_closest_pairs_win() -> None:
    # 1.4 could match either gt; it must go to 1.5 (closer), leaving 1.0 for 1.05
    s = match_events([1.0, 1.5], [1.05, 1.4], tol_s=0.5)
    assert (s.tp, s.fp, s.fn) == (2, 0, 0)


def test_empty_cases() -> None:
    s = match_events([], [], tol_s=0.5)
    assert s.f1 == 0.0 and math.isnan(s.pct_error)
    s = match_events([1.0], [], tol_s=0.5)
    assert (s.fn, s.recall) == (1, 0.0)
