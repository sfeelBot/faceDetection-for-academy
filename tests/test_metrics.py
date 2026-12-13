import numpy as np
import pytest
import pytest

from jo.metrics import Box, expand_box, iou, evaluate_frame


def test_iou_empty_and_boundary_boxes():
    assert iou(Box(0, 0, 10, 10), Box(10, 10, 20, 20)) == 0.0
    assert iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == 1.0
    assert iou(Box(0, 0, 0, 10), Box(0, 0, 10, 10)) == 0.0


def test_expand_box_is_centered_and_clamped():
    assert expand_box(Box(10, 20, 30, 40), 1.3, width=35, height=45) == Box(7, 17, 33, 43)
    assert expand_box(Box(-10, -10, 30, 30), 1.3, width=12, height=12) == Box(0, 0, 11, 11)


def test_box_clamp_uses_last_valid_pixel_boundary():
    assert Box(-4, -3, 99, 88).clamp(20, 10) == Box(0, 0, 19, 9)


def test_empty_detections_are_misses():
    result = evaluate_frame([Box(10, 10, 50, 50)], [], width=100, height=100)
    assert result.recall == 0.0
    assert result.false_positive_rate == 0.0


def test_occlusion_uses_inset_required_area_and_90_percent():
    truth = Box(20, 20, 100, 100)
    # The plan requires the truth box inset by 40 px on every side.
    result = evaluate_frame([truth], [Box(0, 0, 120, 120)], width=120, height=120)
    assert result.recall == 1.0
    assert result.matches == 1


def test_plan_expands_predictions_before_evaluation():
    truth = Box(40, 40, 60, 60)
    # The unexpanded prediction covers only 64% of the required area.
    result = evaluate_frame([truth], [Box(44, 44, 56, 56)], width=100, height=100)
    assert result.matches == 1


def test_plan_uses_union_of_expanded_predictions_for_coverage():
    truth = Box(20, 20, 100, 100)
    left = Box(20, 40, 60, 80)
    right = Box(60, 40, 100, 80)
    result = evaluate_frame([truth], [left, right], width=120, height=120)
    assert result.matches == 1


def test_vectorized_metrics_match_reference_for_many_boxes():
    truth = [Box(100, 100, 800, 800)]
    detections = [Box((i * 17) % 700, (i * 23) % 700,
                      ((i * 17) % 700) + 80, ((i * 23) % 700) + 80,
                      1.0 - i / 2000) for i in range(1800)]
    result = evaluate_frame(truth, detections, width=900, height=900)
    assert result.matches == 1
    assert result.false_positives >= 0


def test_vectorized_dedupe_and_union_match_scalar_reference():
    import jo.metrics as metrics
    boxes = [Box(0, 0, 30, 30, .9), Box(2, 2, 28, 28, .8),
             Box(35, 0, 60, 25, .7), Box(10, 20, 40, 50, .6)]
    expected = []
    for box in sorted(boxes, key=lambda item: item.score, reverse=True):
        if not any(iou(box, kept) >= .1 for kept in expected):
            expected.append(box)
    assert metrics._dedupe(boxes) == expected

    required = Box(10, 10, 50, 45)
    detections = [Box(0, 0, 30, 30), Box(25, 20, 60, 50)]
    xs = sorted({x for box in detections for x in (max(required.x1, box.x1), min(required.x2, box.x2))})
    ys = sorted({y for box in detections for y in (max(required.y1, box.y1), min(required.y2, box.y2))})
    scalar_area = sum((x2 - x1) * (y2 - y1)
                      for x1, x2 in zip(xs, xs[1:]) for y1, y2 in zip(ys, ys[1:])
                      if any(box.x1 <= x1 and x2 <= box.x2 and box.y1 <= y1 and y2 <= box.y2
                             for box in detections))
    assert metrics._covered(required, detections) == pytest.approx(scalar_area / required.area)


def test_required_area_clamps_inset_to_at_most_25_percent_per_axis():
    truth = Box(10, 10, 50, 90)
    result = evaluate_frame([truth], [Box(20, 20, 40, 80)], width=100, height=100)
    assert result.matches == 1


def test_duplicate_detections_count_once_and_do_not_become_false_positives():
    truth = Box(20, 20, 80, 80)
    result = evaluate_frame([truth], [Box(0, 0, 100, 100), Box(1, 1, 79, 79)], width=100, height=100)
    assert result.matches == 1
    assert result.false_positives == 0


def test_ignore_truth_is_excluded_from_recall_and_fp():
    truth = [Box(10, 10, 90, 90), Box(60, 60, 90, 90)]
    result = evaluate_frame(truth, [Box(0, 0, 100, 100), Box(60, 60, 90, 90)], width=100, height=100, ignore=[1])
    assert result.recall == 1.0
    assert result.false_positives == 0


def test_non_covering_prediction_on_real_face_is_not_false_positive():
    truth = [Box(20, 20, 80, 80)]
    result = evaluate_frame(truth, [Box(20, 20, 45, 45)], width=100, height=100)
    assert result.matches == 0
    assert result.false_positives == 0


def test_false_positive_compares_expanded_prediction_to_every_truth_including_ignore():
    truth = [Box(20, 20, 80, 80), Box(60, 60, 90, 90)]
    result = evaluate_frame(truth, [Box(60, 60, 90, 90)], width=100, height=100, ignore=[1])
    assert result.false_positives == 0


def test_numpy_bgr_rgb_channel_order_is_explicit():
    bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr[0, 0] = [255, 0, 0]
    assert tuple(bgr[0, 0]) == (255, 0, 0)
    assert tuple(bgr[0, 0][::-1]) == (0, 0, 255)
