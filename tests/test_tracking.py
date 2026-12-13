import pytest

from jo.metrics import Box
from jo.tracking import (
    frames_for_gap,
    interpolate_track_boxes,
    link_detections,
    select_temporal_parameters,
)


def test_gap_uses_actual_fps_and_rounds():
    assert frames_for_gap(0.5, 29.97) == 15
    assert frames_for_gap(0.5, 60.0) == 30


def test_link_detections_starts_high_confidence_and_recovers_low_confidence():
    frames = {
        0: [Box(10, 10, 20, 20, .9)],
        1: [Box(11, 10, 21, 20, .2)],
        2: [],
        3: [Box(13, 10, 23, 20, .8)],
    }
    tracks = link_detections(frames, t_high=.7, t_low=.1, gap_frames=2, min_len=1)
    assert tracks[0][0].x1 == 10
    assert tracks[1][0].x1 == 11
    assert tracks[2][0].x1 == 12
    assert tracks[3][0].x1 == 13


def test_short_tracks_are_dropped_and_selection_is_tune_only():
    frames = {0: [Box(0, 0, 2, 2, .9)]}
    assert interpolate_track_boxes(frames, fps=30, gap_seconds=0.5, min_len=2) == {}
    rows = [
        {"t_high": .7, "t_low": .1, "gap_seconds": 0.5, "min_len": 1, "recall": .99, "false_positive_frame_rate": .01},
        {"t_high": .8, "t_low": .2, "gap_seconds": 0.0, "min_len": 3, "recall": .995, "false_positive_frame_rate": .01},
    ]
    assert select_temporal_parameters(rows)["best"] == rows[1]


def test_selection_rejects_missing_gate_metrics():
    with pytest.raises(ValueError):
        select_temporal_parameters([{"recall": .995}])


def test_tracks_extend_both_directions_and_interpolate_each_track():
    frames = {
        2: [Box(10, 10, 20, 20, .9), Box(100, 10, 110, 20, .9)],
        4: [Box(14, 10, 24, 20, .9), Box(104, 10, 114, 20, .9)],
    }
    result = link_detections(frames, t_high=.5, t_low=.5, gap_frames=2, min_len=2,
                             frame_start=0, frame_end=6)
    assert result[0][0].x1 == 10
    assert result[1][1].x1 == 100
    assert result[3][0].x1 == 12
    assert result[6][1].x1 == 104


def test_scene_break_splits_tracks_and_min_len_is_per_track():
    frames = {0: [Box(0, 0, 10, 10, .9)], 1: [Box(1, 0, 11, 10, .9)],
              2: [Box(2, 0, 12, 10, .9)], 3: [Box(3, 0, 13, 10, .9)]}
    result = link_detections(frames, t_high=.5, t_low=.5, gap_frames=2, min_len=2,
                             frame_start=0, frame_end=3, scene_breaks={2})
    assert set(result) == {0, 1, 2, 3}


def test_first_scene_extension_stops_at_first_scene_break():
    frames = {8: [Box(10, 10, 20, 20, .9)]}
    result = link_detections(frames, t_high=.5, t_low=.5, gap_frames=5, min_len=1,
                             frame_start=0, frame_end=30, scene_breaks={10, 20})
    assert set(result) == set(range(3, 10))


def test_scene_end_gap_extends_only_to_scene_end():
    frames = {2: [Box(10, 10, 20, 20, .9)]}
    result = link_detections(frames, t_high=.5, t_low=.5, gap_frames=None, min_len=1,
                             frame_start=0, frame_end=9, scene_breaks={5})
    assert set(result) == set(range(0, 5))


def test_selection_returns_null_best_when_no_low_false_positive_configuration():
    rows = [{"t_high": .5, "t_low": .1, "gap_seconds": 0, "min_len": 1,
             "recall": .99, "false_positive_frame_rate": .5}]
    selected = select_temporal_parameters(rows)
    assert selected["best"] is None
    assert selected["minimum_false_positive"]["false_positive_frame_rate"] == .5


def test_middle_scene_hold_is_bounded_by_gap_and_scene():
    frames = {12: [Box(10, 10, 20, 20, .9)]}
    kwargs = dict(t_high=.7, t_low=.1, min_len=1, frame_start=0, frame_end=30, scene_breaks={10, 20})
    assert [i for i, b in link_detections(frames, gap_frames=0, **kwargs).items() if b] == [12]
    assert [i for i, b in link_detections(frames, gap_frames=None, **kwargs).items() if b] == list(range(10, 20))
