"""Deterministic box metrics used for detector selection."""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    def clamp(self, width: int, height: int) -> "Box":
        return Box(max(0, min(self.x1, width - 1)), max(0, min(self.y1, height - 1)),
                   max(0, min(self.x2, width - 1)), max(0, min(self.y2, height - 1)), self.score)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


def iou(a: Box, b: Box) -> float:
    intersection = Box(max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)).area
    union = a.area + b.area - intersection
    return intersection / union if union else 0.0


def expand_box(box: Box, factor: float = 1.3, *, width: int, height: int) -> Box:
    if factor < 1:
        raise ValueError("factor must be at least 1")
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    half_w, half_h = (box.x2 - box.x1) * factor / 2, (box.y2 - box.y1) * factor / 2
    return Box(round(cx - half_w), round(cy - half_h), round(cx + half_w), round(cy + half_h)).clamp(width, height)


def required_occlusion_area(truth: Box, *, width: int, height: int, grid_error: int = 40) -> Box:
    """Inset truth by 40 px, clamping each axis to at most 25% of its side."""
    inset_x = min(float(grid_error), (truth.x2 - truth.x1) * 0.25)
    inset_y = min(float(grid_error), (truth.y2 - truth.y1) * 0.25)
    return Box(round(truth.x1 + inset_x), round(truth.y1 + inset_y),
               round(truth.x2 - inset_x), round(truth.y2 - inset_y)).clamp(width, height)


def _covered(required: Box, detections: Iterable[Box]) -> float:
    if required.area == 0:
        return 0.0
    mask = np.zeros((required.y2 - required.y1, required.x2 - required.x1), dtype=bool)
    for detection in detections:
        x1 = max(required.x1, detection.x1)
        y1 = max(required.y1, detection.y1)
        x2 = min(required.x2, detection.x2)
        y2 = min(required.y2, detection.y2)
        if x1 < x2 and y1 < y2:
            mask[y1 - required.y1:y2 - required.y1, x1 - required.x1:x2 - required.x1] = True
    return float(mask.sum()) / required.area


def _dedupe(boxes: Sequence[Box]) -> list[Box]:
    if not boxes:
        return []
    scores = np.asarray([box.score for box in boxes], dtype=np.float64)
    ordered = np.argsort(-scores, kind="stable")
    kept: list[Box] = []
    kept_coords = np.empty((0, 4), dtype=np.float64)
    for index in ordered:
        box = boxes[int(index)]
        coords = np.asarray([box.x1, box.y1, box.x2, box.y2], dtype=np.float64)
        if kept_coords.size:
            intersection_x1 = np.maximum(coords[0], kept_coords[:, 0])
            intersection_y1 = np.maximum(coords[1], kept_coords[:, 1])
            intersection_x2 = np.minimum(coords[2], kept_coords[:, 2])
            intersection_y2 = np.minimum(coords[3], kept_coords[:, 3])
            intersection = (np.maximum(0, intersection_x2 - intersection_x1) *
                            np.maximum(0, intersection_y2 - intersection_y1))
            area = max(0, box.x2 - box.x1) * max(0, box.y2 - box.y1)
            kept_area = np.maximum(0, kept_coords[:, 2] - kept_coords[:, 0]) * np.maximum(0, kept_coords[:, 3] - kept_coords[:, 1])
            union = area + kept_area - intersection
            if np.any(np.divide(intersection, union, out=np.zeros_like(intersection), where=union != 0) >= 0.1):
                continue
        kept.append(box)
        kept_coords = np.vstack((kept_coords, coords))
    return kept


@dataclass(frozen=True)
class FrameMetrics:
    recall: float
    false_positive_rate: float
    matches: int
    truth_count: int
    false_positives: int


def evaluate_frame(truth: Sequence[Box], detections: Sequence[Box], *, width: int, height: int,
                   ignore: Sequence[int] = (), grid_error: int = 40, threshold: float = 0.9) -> FrameMetrics:
    ignored = set(ignore)
    usable_truth = [(i, box.clamp(width, height)) for i, box in enumerate(truth) if i not in ignored]
    expanded_detections = [expand_box(box.clamp(width, height), width=width, height=height)
                           for box in detections if box.clamp(width, height).area]
    matches = 0
    for _, gt in usable_truth:
        required = required_occlusion_area(gt, width=width, height=height, grid_error=grid_error)
        if _covered(required, expanded_detections) >= threshold:
            matches += 1
    fp_candidates = _dedupe(expanded_detections)
    all_truth = [box.clamp(width, height) for box in truth]
    false_positives = sum(not any(iou(detection, gt) >= 0.1 for gt in all_truth)
                          for detection in fp_candidates)
    count = len(usable_truth)
    return FrameMetrics(matches / count if count else 0.0,
                        false_positives / len(fp_candidates) if fp_candidates else 0.0,
                        matches, count, false_positives)

