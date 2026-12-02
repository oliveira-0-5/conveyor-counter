"""Group-aware train/val/test split.

Frames from the same moment of a video are nearly identical. If one lands in train
and its twin in test, the test score measures memory, not generalisation (leakage).
So we first assign every image to a *group* (a scene / moment), then split whole
groups, never individual images.
"""

import random
from collections.abc import Hashable, Sequence


def gap_groups(positions: Sequence[float], max_gap: float) -> list[int]:
    """Group sorted-or-unsorted 1-D positions (frame numbers, timestamps).

    Consecutive positions (after sorting) closer than or equal to `max_gap` share a
    group. Returns one group id per input, in input order.
    """
    order = sorted(range(len(positions)), key=lambda k: positions[k])
    groups = [0] * len(positions)
    gid = 0
    for prev, cur in zip([None, *order[:-1]], order, strict=True):
        if prev is not None and positions[cur] - positions[prev] > max_gap:
            gid += 1
        groups[cur] = gid
    return groups


def merge_linked_groups(groups: Sequence[str], links: Sequence[tuple[int, int]]) -> list[str]:
    """Merge groups connected by links between their items (union-find).

    `links` are item index pairs known to show the same thing (e.g. the same physical
    box). Merging is transitive: if A links to B and B to C, all three become one group.
    Each merged group takes the alphabetically first name among its members.
    """
    parent = {g: g for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]  # path halving keeps trees shallow
            g = parent[g]
        return g

    for i, j in links:
        a, b = sorted((find(groups[i]), find(groups[j])))
        parent[b] = a
    return [find(g) for g in groups]


def split_groups(
    groups: Sequence[Hashable],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[str]:
    """Assign each item to 'train' / 'val' / 'test' so that a group never spans two sets.

    Greedy: shuffle groups (seeded), place the largest first, each into the split that is
    furthest below its target size. Large groups first keeps the final ratios close to the
    targets; the shuffle only breaks ties between equal-sized groups.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    names = ("train", "val", "test")
    sizes: dict[Hashable, int] = {}
    for g in groups:
        sizes[g] = sizes.get(g, 0) + 1

    group_ids = list(sizes)
    random.Random(seed).shuffle(group_ids)
    group_ids.sort(key=lambda g: sizes[g], reverse=True)  # stable: keeps shuffled ties

    total = len(groups)
    filled = dict.fromkeys(names, 0)
    assignment: dict[Hashable, str] = {}
    for g in group_ids:
        # deficit = how many items this split still needs to reach its target
        target = max(names, key=lambda s: ratios[names.index(s)] * total - filled[s])
        assignment[g] = target
        filled[target] += sizes[g]
    return [assignment[g] for g in groups]
