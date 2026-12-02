from conveyor_counter.extract_domain_frames import select_frames, short_id, spread


def test_spread_is_even_and_inside_range() -> None:
    assert spread(0, 100, 4) == [12, 37, 62, 87]
    assert spread(10, 12, 5) == [10, 11]  # never more frames than available
    assert spread(5, 5, 3) == []


def test_adapt_and_test_never_touch() -> None:
    roles = select_frames(n_frames=209, n_adapt=15, n_test=10)
    assert len(roles["adapt"]) == 15 and len(roles["test"]) == 10
    assert max(roles["adapt"]) < int(209 * 0.60)
    assert min(roles["test"]) >= int(209 * 0.70)
    assert max(roles["test"]) < 209


def test_short_id() -> None:
    assert short_id("5903898-hd_1920_1080_30fps") == "5903898"
    assert short_id("mixkit-parcels-on-a-conveyor-belt-20770-hd-ready") == "mixkit-20770"
