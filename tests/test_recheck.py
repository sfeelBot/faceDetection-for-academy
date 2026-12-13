import json

import numpy as np

from jo.metrics import Box, iou
from jo.tracking import link_detections, link_detections_tracked
from jo.recheck import (
    C3Features,
    TrackedBox,
    background_median,
    c3_features,
    crop_box,
    restore_crop_box,
    should_reject,
    scene_segments,
    cache_key,
    cap_hold,
    chain,
    uncovered_runs,
    close_gaps,
    deficiency_requests,
    recheck_frames,
)


def test_tracked_box_provenance_and_trust_are_explicit():
    assert TrackedBox(Box(1, 2, 5, 8, .8), "detected", .8, 3).trusted
    assert not TrackedBox(Box(1, 2, 5, 8), "held", None, 3).trusted
    assert TrackedBox(Box(1, 2, 5, 8), "redetected", .6, 3).trusted


def test_crop_coordinates_restore_to_original_frame():
    original = Box(100, 200, 140, 260, .5)
    crop = crop_box(original, width=1920, height=1080)
    local = Box(20, 30, 60, 90, .7)
    restored = restore_crop_box(local, crop)
    assert restored == Box(crop.x0 + 20, crop.y0 + 30, crop.x0 + 60, crop.y0 + 90, .7)
    assert iou(restored, Box(crop.x0 + 20, crop.y0 + 30, crop.x0 + 60, crop.y0 + 90)) == 1


def test_scene_segments_use_breaks_and_cover_every_frame():
    assert scene_segments(10, [3, 7]) == [(0, 2), (3, 6), (7, 9)]


def test_background_median_excludes_expanded_detection_pixels():
    frames = {0: np.full((4, 4), 10, np.uint8), 1: np.full((4, 4), 20, np.uint8), 2: np.full((4, 4), 30, np.uint8)}
    detections = {0: [Box(0, 0, 4, 4, .9)], 1: [], 2: []}
    bg = background_median(frames, detections, sample_indices=[0, 1, 2])
    assert int(bg[0, 0]) == 25


def test_c3_features_accepts_original_resolution_background():
    image = np.zeros((8, 12, 3), np.uint8)
    bg = np.zeros((8, 12), np.float32)
    assert c3_features(image, Box(2, 2, 6, 6), bg, 12).chalk_ratio == 1.0


def test_reject_requires_redetection_failure_and_c3_or_both_c1_c2():
    features = C3Features(chalk_ratio=.9, background_ratio=.1, skin_ratio=.0)
    box = TrackedBox(Box(10, 10, 20, 20), "held", None, 1)
    assert should_reject(box, redetected=False, c1=False, c2_excess=False, features=features, delta=12, theta=.8)
    assert not should_reject(box, redetected=True, c1=True, c2_excess=True, features=features, delta=12, theta=.8)
    assert not should_reject(TrackedBox(Box(10, 950, 20, 1000), "held", None, 1), redetected=False,
                              c1=False, c2_excess=False, features=features, delta=12, theta=.8)



def _item(source, x=10, track=1, score=None):
    return TrackedBox(Box(x, 10, x + 10, 20), source, score, track)


def test_hold_cap_cuts_only_boxes_far_from_a_detection():
    items = {f: [_item("detected", score=.9) if f in (0, 20) else _item("held")] for f in range(0, 31)}
    kept = cap_hold(items, 3)
    assert sorted(kept) == [0, 1, 2, 3, 17, 18, 19, 20, 21, 22, 23]


def test_deficiency_requests_point_at_the_current_frame():
    items = {0: [_item("detected", score=.9)], 2: [_item("held")]}
    assert deficiency_requests(items, frame_count=4) == [(1, items[0][0]), (3, items[2][0])]


def test_recheck_removes_empty_board_hold_and_adds_redetected_missing_box():
    held, seen = _item("held", x=10), _item("detected", x=100, track=2, score=.9)
    items = {0: [seen], 1: [held]}
    ev = {cache_key(1, held.box): {"boxes": [], "F": {12: .99}},
          cache_key(1, seen.box): {"boxes": [Box(100, 10, 110, 20, .7)], "F": {12: 0.0}}}
    final, rejected = recheck_frames(items, ev, delta=12, theta=.9, segments=[(0, 1)], frame_count=2)
    assert [x.source for x in final[1]] == ["redetected"]
    assert [r["frame"] for r in rejected] == [1]


def test_tracked_render_matches_plain_render_with_appearance_stop():
    frames = {i: [] for i in range(6)}
    frames[1] = [Box(10, 10, 20, 20, .9)]
    gray = {i: np.zeros((36, 64), np.uint8) for i in range(6)}
    gray[4][:] = 200
    kwargs = dict(t_high=.5, t_low=.3, gap_frames=None, min_len=1, frame_start=0, frame_end=5,
                  gray_frames=gray, appearance_threshold=25)
    plain = link_detections(frames, **kwargs)
    tracked = link_detections_tracked(frames, **kwargs)
    coords = lambda boxes: [(b.x1, b.y1, b.x2, b.y2) for b in boxes]
    assert {f: coords(x.box for x in v) for f, v in tracked.items()} == {f: coords(v) for f, v in plain.items()}
    assert 4 not in tracked


def test_close_gaps_fills_short_same_track_holes_but_not_removed_or_long_ones():
    items = {0: [_item("detected", x=0, score=.9)], 4: [_item("detected", x=40, score=.9)],
             40: [_item("detected", x=40, score=.9)]}
    filled = close_gaps(items, limit=15, skip={(2, 1)})
    assert sorted(filled) == [0, 1, 3, 4, 40]
    assert filled[1][0].box == Box(10, 10, 20, 20) and filled[1][0].source == "interpolated"


def test_chain_follows_redetections_then_pads_and_stops():
    seen = {9: Box(12, 10, 22, 20), 8: Box(14, 10, 24, 20)}
    out = chain(Box(10, 10, 20, 20), [9, 8, 7, 6, 5, 4], lambda f, seed: seen.get(f), misses=2, pad=3)
    assert [f for f, _ in out] == [9, 8, 7, 6, 5]
    assert out[1][1] == seen[8] and out[-1][1] == seen[8]


def test_uncovered_runs_ignore_low_boxes():
    low = TrackedBox(Box(10, 950, 20, 990), "held", None, 9)
    items = {0: [_item("detected", score=.9)], 1: [low], 3: [_item("held")]}
    assert uncovered_runs(items, frame_count=5) == [(1, 2), (4, 4)]
