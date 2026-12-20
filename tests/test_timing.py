import pytest
from ar_wordsearch.video.timing import StageTimer


def test_median_fps_ignores_warmup_and_outliers():
    t = StageTimer(warmup=2)
    for total in [0.5, 0.5] + [0.05] * 20 + [0.2] * 3:        # two slow warm-up frames, three stalls
        t.record(total, {"process": total * 0.8})
    s = t.summary()
    assert s["median_fps"] == pytest.approx(20.0)
    assert s["warmup_frames_skipped"] == 2
    assert s["meets_15_fps"] is True
    assert s["slowest_5_percent_fps"] < s["median_fps"]


def test_below_15_fps_is_reported():
    t = StageTimer(warmup=0)
    for _ in range(10):
        t.record(0.1, {})
    assert t.summary()["meets_15_fps"] is False


def test_recent_fps_uses_the_last_window_only():
    t = StageTimer(window=5, warmup=0)
    for total in [1.0] * 10 + [0.02] * 5:
        t.record(total, {})
    assert t.recent_fps() == pytest.approx(50.0)


def test_stage_medians_and_late_stage_alignment():
    t = StageTimer(warmup=0)
    t.record(0.03, {"capture": 0.01})
    t.record(0.03, {"capture": 0.01, "render": 0.02})         # 'render' appears on the second frame
    assert len(t.stages["render"]) == len(t.totals) == 2
    ms = t.summary()["stage_median_ms"]
    assert ms["capture"] == pytest.approx(10.0)


def test_empty_summary_does_not_crash():
    assert StageTimer().summary() == {"frames": 0, "median_fps": None}


def test_context_manager_times_a_stage():
    import time
    t = StageTimer(warmup=0)
    t.begin()
    with t.stage("work"):
        time.sleep(0.02)
    t.end()
    assert 15 < t.recent_stage_ms()["work"] < 80


def test_stalls_are_counted_and_located():
    t = StageTimer(warmup=1)
    t.record(0.5, {"display": 0.5})                 # warm-up frame: ignored
    for _ in range(20):
        t.record(0.03, {"capture": 0.03})
    t.record(0.4, {"capture": 0.39, "decode": 0.001})
    s = t.summary()
    assert s["stalls_over_100ms"] == 1 and s["stall_time_s"] == pytest.approx(0.4)
    assert s["worst_frames"][0]["frame"] == 21 and s["worst_frames"][0]["stage_ms"]["capture"] == pytest.approx(390.0)
