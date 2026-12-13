import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from jo.mosaic import (
    apply_mosaic,
    build_frame_boxes,
    load_boxes,
    smooth_boxes,
    validate_boxes,
)


def _box(x1=10, y1=10, x2=20, y2=20, track_id=1, source="detected"):
    return {"box": [x1, y1, x2, y2], "track_id": track_id, "source": source}


def test_smoothing_is_limited_to_continuous_track_runs_and_keeps_union():
    rows = {
        0: [_box(10, 10, 20, 20)],
        1: [_box(12, 10, 22, 20)],
        2: [_box(14, 10, 24, 20)],
        10: [_box(100, 10, 110, 20)],
    }

    result = smooth_boxes(rows, radius=3)

    assert result[1][0]["box"] == [12, 10, 22, 20]
    assert result[2][0]["box"] == [12, 10, 24, 20]
    assert result[10][0]["box"] == [100, 10, 110, 20]


@pytest.mark.parametrize("box", [[0, 0, 40, 40], [60, 0, 100, 40], [0, 60, 40, 100], [60, 60, 100, 100],
                                 [30, 0, 70, 40], [30, 60, 70, 100], [0, 30, 40, 70], [60, 30, 100, 70]])
def test_edge_boxes_are_fully_opaque_and_within_the_grid(box):
    frame = np.random.default_rng(1).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    x1, y1, x2, y2 = box

    inner = apply_mosaic(frame, [_box(*box)], max_grid=4)[y1:y2, x1:x2]

    # Any pixel blended with the noise would add a colour beyond the 4x4 blocks.
    assert len(np.unique(inner.reshape(-1, 3), axis=0)) <= 16


def test_apply_mosaic_leaves_pixels_outside_mask_unchanged():
    frame = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
    result = apply_mosaic(frame, [_box(4, 4, 8, 8)], max_grid=8)

    assert np.array_equal(result[:2], frame[:2])
    assert np.array_equal(result[10:], frame[10:])


def test_fewer_blocks_hide_more_and_the_default_is_eight():
    frame = np.random.default_rng(1).integers(0, 255, (96, 96, 3), np.uint8)
    boxes = [_box(16, 16, 80, 80)]
    assert np.array_equal(apply_mosaic(frame, boxes), apply_mosaic(frame, boxes, max_grid=8))
    colours = lambda grid: len(np.unique(apply_mosaic(frame, boxes, max_grid=grid)[20:76, 20:76].reshape(-1, 3), axis=0))
    assert colours(4) < colours(8)

def test_manual_boxes_are_inclusive_and_not_smoothed():
    faces = {"0": [_box()], "1": [_box()]}
    manual = [{"from": 0, "to": 1, "box": [2, 2, 4, 4]}]

    result = build_frame_boxes(faces, manual, frame_count=2, width=20, height=20)

    assert [item["box"] for item in result[0]] == [[10, 10, 20, 20], [2, 2, 4, 4]]
    assert result[0][1]["source"] == "manual"
    assert result[0][1]["track_id"] == -1
    assert result[1][1]["track_id"] == -1


def test_invalid_input_is_rejected_before_render():
    with pytest.raises(ValueError, match="frame"):
        validate_boxes({"2": [_box()]}, frame_count=2, width=100, height=100)
    with pytest.raises(ValueError, match="coordinates"):
        validate_boxes({"0": [_box(5, 5, 5, 6)]}, frame_count=1, width=100, height=100)
    with pytest.raises(ValueError, match="overlap"):
        validate_boxes({"0": [_box(200, 200, 210, 210)]}, frame_count=1, width=100, height=100)


def test_empty_faces_is_rejected(tmp_path):
    path = tmp_path / "faces.json"
    path.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_boxes(path, frame_count=1, width=100, height=100)


@pytest.mark.parametrize("style", ["mosaic", "blur"])
def test_nested_small_box_does_not_reveal_finer_detail(style):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    # Big box covers 4..196 after expansion: 8 blocks of 24px. Scramble inside one block, same mean.
    scrambled = frame.copy()
    scrambled[100:124, 100:124] = frame[100:124, 100:124][::-1, ::-1]
    boxes = [_box(36, 36, 164, 164), _box(104, 104, 116, 116, track_id=2)]

    for order in (boxes, boxes[::-1]):
        assert np.array_equal(apply_mosaic(frame, order, style=style), apply_mosaic(scrambled, order, style=style))



def test_blur_is_smooth_differs_from_mosaic_and_keeps_the_same_region():
    frame = np.random.default_rng(1).integers(0, 255, (96, 96, 3), np.uint8)
    boxes = [_box(32, 32, 64, 64)]  # covers 24..72 once expanded
    mosaic, blur = apply_mosaic(frame, boxes), apply_mosaic(frame, boxes, style="blur")
    assert np.array_equal(apply_mosaic(frame, boxes, style="mosaic"), mosaic)
    assert not np.array_equal(blur, mosaic)
    step = lambda image: np.abs(np.diff(image[32:64, 32:64].astype(int), axis=1)).max()
    assert step(blur) < step(mosaic) / 2, "no block edges"
    assert np.array_equal(blur[:2], frame[:2]) and np.array_equal(blur[:, -2:], frame[:, -2:])
    spread = lambda grid: apply_mosaic(frame, boxes, max_grid=grid, style="blur")[32:64, 32:64].std()
    assert spread(2) < spread(8), "fewer blocks hide more"
    with pytest.raises(ValueError, match="style"):
        apply_mosaic(frame, boxes, style="smear")
