"""The exact frame rate is used for durations and speeds; the rounded rate in the file name is only a fallback."""
import json

import pytest

from utils.core import frame_rates


@pytest.fixture
def store(tmp_path, monkeypatch):
    (tmp_path / "manifest").mkdir()
    monkeypatch.setattr("utils.segmentation.store.configured_segmentation_root", lambda: str(tmp_path))
    monkeypatch.delenv("CROWD_FRAME_RATES", raising=False)
    frame_rates.clear_cache()
    yield tmp_path
    frame_rates.clear_cache()


def test_manifest_rate_wins(store):
    (store / "manifest" / "a_b_10_30.json").write_text(json.dumps({"video_fps": 29.97002997}))
    assert frame_rates.segment_fps("a_b_10_30") == pytest.approx(29.97002997)


def test_table_then_name(store, monkeypatch, tmp_path):
    table = tmp_path / "rates.csv"
    table.write_text("video_id,video_fps\nvid,23.976\n")
    assert frame_rates.segment_fps("vid_0_24") == 24.0
    assert frame_rates.recorded_fps("vid_0_24") is None
    monkeypatch.setenv("CROWD_FRAME_RATES", str(table))
    frame_rates.clear_cache()
    assert frame_rates.segment_fps("vid_0_24") == pytest.approx(23.976)


def test_unusable_values(store):
    (store / "manifest" / "v_0_25.json").write_text(json.dumps({"video_fps": None}))
    assert frame_rates.segment_fps("v_0_25") == 25.0
    assert frame_rates.segment_fps("no-rate") is None


def test_checkpoint_key_follows_the_rate():
    try:
        import analysis
    except SystemExit:  # common.py stops when the local config lacks a setting
        pytest.skip("analysis.py needs a config with every setting of default.config")
    task = {"filename_no_ext": "v_0_30", "video_locality_id": 1, "time_video": 5.0, "fps": 30.0}
    old = analysis._BatchCheckpoint.task_key(task)
    assert old == ("v_0_30", 1, 5.0)
    assert analysis._BatchCheckpoint.task_key({**task, "fps": 29.97}) != old
