import pytest

from review import FILES, byte_range


def test_partial_playback():
    assert byte_range(None, 100) == (0, 99)
    assert byte_range("bytes=0-1", 100) == (0, 1)
    assert byte_range("bytes=-20", 100) == (80, 99)
    assert byte_range("bytes=10-", 100) == (10, 99)
    assert byte_range("bytes=10-150", 100) == (10, 99)
    for invalid in ("bytes=100-", "bytes=9-3", "bytes=-", "bytes=-0", "bytes=2-4,5-7"):
        with pytest.raises(ValueError):
            byte_range(invalid, 100)


def test_allowlist():
    assert "/media/silver-4000-pro.mp4" in FILES
    assert "/media/../real.sqlite" not in FILES
    assert not any(path.suffix == ".sqlite" for path in FILES.values())


def test_event_queue_uses_searchable_timestamps():
    from review import event_queue

    entries = [
        {"kind": kind, "event_ms": ms, "searchable": ms != 1200}
        for kind, ms in [
            ("enemy_death", 1200),
            ("enemy_death", 2000),
            ("enemy_death", 3000),
            ("teammate_death", 4500),
            ("spike_planted", 5000),
        ]
    ]
    assert event_queue(entries) == [
        (4500, "Teammate death"),
        (2000, "Enemy death"),
        (5000, "Spike planted"),
        (3000, "Enemy death"),
    ]
