"""Tests for step 1.7: caching slow model outputs."""

from ski_paths.cache import cached_stage


class Counter:
    def __init__(self, value):
        self.calls = 0
        self.value = value

    def __call__(self):
        self.calls += 1
        return self.value


def test_second_call_skips_compute(tmp_path):
    compute = Counter([1, 2, 3])
    first = cached_stage(str(tmp_path), "clip", "depth", {"model": "a"}, compute)
    second = cached_stage(str(tmp_path), "clip", "depth", {"model": "a"}, compute)
    assert first == second == [1, 2, 3]
    assert compute.calls == 1


def test_changed_settings_recompute(tmp_path):
    """Switching models must not return the old model's saved output."""
    cached_stage(str(tmp_path), "clip", "depth", {"model": "a"}, Counter("from model a"))
    result = cached_stage(str(tmp_path), "clip", "depth", {"model": "b"}, Counter("from model b"))
    assert result == "from model b"
