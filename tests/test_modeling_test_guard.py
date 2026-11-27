"""D17: `dfp model test` looks at test once; a second run needs --force."""

import json

import pytest

from drive_failure.modeling.evaluate import RepeatedTestRunError, guard_test_run


def test_first_test_run_is_allowed(tmp_path):
    history, warnings = guard_test_run(tmp_path / "test_runs.json", "abc", "abc", force=False)
    assert history == [] and warnings == []


def test_second_test_run_is_refused_without_force(tmp_path):
    marker = tmp_path / "test_runs.json"
    marker.write_text(json.dumps([{"at": "2026-11-27T12:00:00+00:00"}]))
    with pytest.raises(RepeatedTestRunError, match="already run"):
        guard_test_run(marker, "abc", "abc", force=False)
    history, warnings = guard_test_run(marker, "abc", "abc", force=True)
    assert len(history) == 1 and "--force" in warnings[0]


def test_changed_config_is_refused_without_force(tmp_path):
    with pytest.raises(RepeatedTestRunError, match="changed since selection"):
        guard_test_run(tmp_path / "test_runs.json", "abc", "xyz", force=False)
    _, warnings = guard_test_run(tmp_path / "test_runs.json", "abc", "xyz", force=True)
    assert any("differs" in w for w in warnings)
