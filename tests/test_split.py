from collections import Counter

import pytest

from conveyor_counter.split import gap_groups, merge_linked_groups, split_groups


def test_gap_groups_splits_on_large_gaps_in_input_order() -> None:
    # unsorted input: 100 and 101 are one block, 1..3 another, 50 alone
    positions = [101, 1, 50, 2, 100, 3]
    groups = gap_groups(positions, max_gap=5)
    assert groups[1] == groups[3] == groups[5]
    assert groups[0] == groups[4]
    assert len({groups[0], groups[1], groups[2]}) == 3


def test_gap_equal_to_max_gap_stays_in_group() -> None:
    assert gap_groups([0, 30, 61], max_gap=30) == [0, 0, 1]


def test_merge_linked_groups_is_transitive() -> None:
    groups = ["a", "a", "b", "c", "d"]
    merged = merge_linked_groups(groups, links=[(0, 2), (2, 3)])  # a-b, b-c
    assert merged == ["a", "a", "a", "a", "d"]


def test_merge_without_links_is_identity() -> None:
    assert merge_linked_groups(["x", "y"], links=[]) == ["x", "y"]


def _groups(sizes: list[int]) -> list[str]:
    return [f"g{k}" for k, n in enumerate(sizes) for _ in range(n)]


def test_no_group_spans_two_splits() -> None:
    groups = _groups([30, 12, 9, 8, 7, 5, 5, 4, 3, 2, 2, 1])
    splits = split_groups(groups, seed=0)
    per_group: dict[str, set[str]] = {}
    for g, s in zip(groups, splits, strict=True):
        per_group.setdefault(g, set()).add(s)
    assert all(len(s) == 1 for s in per_group.values())


def test_ratios_are_approximately_respected() -> None:
    groups = _groups([3] * 100)  # many small groups -> ratios should be close
    counts = Counter(split_groups(groups, seed=1))
    assert counts["train"] == pytest.approx(210, abs=3)
    assert counts["val"] == pytest.approx(45, abs=3)
    assert counts["test"] == pytest.approx(45, abs=3)


def test_split_is_reproducible_with_seed() -> None:
    groups = _groups([4, 4, 4, 4, 3, 3, 2, 2, 1, 1])
    assert split_groups(groups, seed=7) == split_groups(groups, seed=7)


def test_bad_ratios_raise() -> None:
    with pytest.raises(ValueError):
        split_groups(["a"], ratios=(0.5, 0.5, 0.5))
