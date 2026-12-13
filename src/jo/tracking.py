"""Small, deterministic temporal linking helpers for face boxes."""

from __future__ import annotations

from bisect import bisect_left
from typing import Iterable, Mapping

import cv2
import numpy as np

from .metrics import Box, iou
from .recheck import TrackedBox


def frames_for_gap(gap_seconds: float, fps: float) -> int:
    if gap_seconds < 0 or fps <= 0:
        raise ValueError("gap_seconds must be non-negative and fps must be positive")
    return round(gap_seconds * fps)


def _center_distance(a: Box, b: Box) -> float:
    ax, ay = (a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2
    bx, by = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** .5


def _patch(image: np.ndarray, box: Box, size: int = 16) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1 = max(0, min(int(box.x1), width - 1)), max(0, min(int(box.y1), height - 1))
    x2, y2 = max(x1 + 1, min(int(box.x2), width)), max(y1 + 1, min(int(box.y2), height))
    return cv2.resize(image[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def _appearance_distance(current_frame: int, current_box: Box, anchor_frame: int, anchor_box: Box,
                         gray_frames: Mapping[int, np.ndarray] | None,
                         gray_scale: tuple[float, float] = (1.0, 1.0)) -> float:
    if gray_frames is None:
        return 0.0
    current = gray_frames.get(current_frame)
    anchor = gray_frames.get(anchor_frame)
    if current is None or anchor is None:
        return 0.0
    sx, sy = gray_scale
    def scaled(box: Box) -> Box:
        return Box(round(box.x1 / sx), round(box.y1 / sy), round(box.x2 / sx), round(box.y2 / sy), box.score)
    return float(np.abs(_patch(current, scaled(current_box)) - _patch(anchor, scaled(anchor_box))).mean())


def _appearance_ok(current_frame: int, current_box: Box, anchor_frame: int, anchor_box: Box,
                   gray_frames: Mapping[int, np.ndarray] | None, threshold: float | None,
                   gray_scale: tuple[float, float] = (1.0, 1.0)) -> bool:
    return threshold is None or _appearance_distance(current_frame, current_box, anchor_frame, anchor_box, gray_frames, gray_scale) <= threshold


def _build_tracks(frames: Mapping[int, Iterable[Box]], *, t_high: float, t_low: float,
                  gap_frames: int | None, scene_breaks: Iterable[int]) -> tuple[list[dict], set[int]]:
    if t_low > t_high or (gap_frames is not None and gap_frames < 0):
        raise ValueError("invalid temporal parameters")
    tracks: list[dict] = []
    active: list[dict] = []
    breaks = set(scene_breaks)
    # Empty frames do not change track state; the next observed frame carries
    # the exact frame gap. Keep scene-break indices so they still clear state.
    frame_indices = sorted({index for index, boxes in frames.items() if boxes} | breaks)
    for frame_index in frame_indices:
        if frame_index in breaks:
            active.clear()
        candidates = [box for box in frames.get(frame_index, ()) if box.score >= t_low]
        used: set[int] = set(); next_active: list[dict] = []
        for track in active:
            previous, last_frame = track["boxes"][track["last"]], track["last"]
            if gap_frames is not None and frame_index - last_frame > gap_frames + 1:
                continue
            matches = [(i, box) for i, box in enumerate(candidates) if i not in used and
                       (iou(previous, box) >= .1 or _center_distance(previous, box) <= max(previous.x2 - previous.x1, previous.y2 - previous.y1))]
            if matches:
                i, box = min(matches, key=lambda item: _center_distance(previous, item[1]))
                used.add(i); track["boxes"][frame_index] = box; track["last"] = frame_index; track["count"] += 1
                next_active.append(track)
            elif gap_frames is None or frame_index - last_frame <= gap_frames:
                next_active.append(track)
        for i, box in enumerate(candidates):
            if i in used or box.score < t_high:
                continue
            # Scene zero starts at frame 0 even when there is no explicit break.
            # This makes the first scene obey the same end bound as later scenes.
            track = {"boxes": {frame_index: box}, "last": frame_index, "count": 1,
                     "scene_start": max((b for b in breaks if b <= frame_index), default=0)}
            tracks.append(track); next_active.append(track)
        active = next_active
    return tracks, breaks


def _render_tracks_many(tracks: list[dict], breaks: set[int], *, gap_frames: int | None,
                   min_len: int, frame_start: int | None, frame_end: int | None,
                   gray_frames: Mapping[int, np.ndarray] | None,
                   appearance_thresholds: Iterable[float | None],
                   gray_scale: tuple[float, float],
                   keep_frames: set[int] | None = None) -> dict[float | None, dict[int, list[Box]]]:
    thresholds = tuple(appearance_thresholds)
    results: dict[float | None, dict[int, list[Box]]] = {threshold: {} for threshold in thresholds}
    for track in tracks:
        if track["count"] < min_len:
            continue
        observed = sorted(track["boxes"])
        scene_end = min((b - 1 for b in breaks if b > track["scene_start"]), default=None)
        lo = max(frame_start if frame_start is not None else observed[0],
                 track["scene_start"],
                 observed[0] - gap_frames if gap_frames is not None else track["scene_start"])
        held = observed[-1] + gap_frames if gap_frames is not None else None
        hi = min((v for v in (held, frame_end, scene_end) if v is not None), default=observed[-1])
        indices = sorted(index for index in keep_frames if lo <= index <= hi) if keep_frames is not None else range(lo, hi + 1)
        for index in indices:
            if index in track["boxes"]:
                box = track["boxes"][index]
            elif index < observed[0] or index > observed[-1]:
                box = track["boxes"][observed[0] if index < observed[0] else observed[-1]]
            else:
                left = max(i for i in observed if i < index); right = min(i for i in observed if i > index)
                ratio = (index - left) / (right - left)
                a, b = track["boxes"][left], track["boxes"][right]
                box = Box(*(round(getattr(a, n) + ratio * (getattr(b, n) - getattr(a, n))) for n in ("x1", "y1", "x2", "y2")), min(a.score, b.score))
            distance = 0.0
            if any(threshold is not None for threshold in thresholds):
                anchor = observed[0] if index < observed[0] else observed[-1] if index > observed[-1] else min(observed, key=lambda item: abs(item - index))
                distance = _appearance_distance(index, box, anchor, track["boxes"][anchor], gray_frames, gray_scale)
            for threshold in thresholds:
                if threshold is None or distance <= threshold:
                    results[threshold].setdefault(index, []).append(box)
    return {threshold: {i: sorted(boxes, key=lambda b: (b.x1, b.y1)) for i, boxes in sorted(result.items())}
            for threshold, result in results.items()}


def _render_tracks(tracks: list[dict], breaks: set[int], *, gap_frames: int | None,
                   min_len: int, frame_start: int | None, frame_end: int | None,
                   gray_frames: Mapping[int, np.ndarray] | None,
                   appearance_threshold: float | None,
                   gray_scale: tuple[float, float]) -> dict[int, list[Box]]:
    return _render_tracks_many(tracks, breaks, gap_frames=gap_frames, min_len=min_len, frame_start=frame_start,
                               frame_end=frame_end, gray_frames=gray_frames,
                               appearance_thresholds=(appearance_threshold,), gray_scale=gray_scale)[appearance_threshold]


def link_detections(frames: Mapping[int, Iterable[Box]], *, t_high: float, t_low: float,
                    gap_frames: int | None, min_len: int, frame_start: int | None = None,
                    frame_end: int | None = None, scene_breaks: Iterable[int] = (),
                    gray_frames: Mapping[int, np.ndarray] | None = None,
                    appearance_threshold: float | None = None,
                    gray_scale: tuple[float, float] = (1.0, 1.0)) -> dict[int, list[Box]]:
    tracks, breaks = _build_tracks(frames, t_high=t_high, t_low=t_low, gap_frames=gap_frames, scene_breaks=scene_breaks)
    return _render_tracks(tracks, breaks, gap_frames=gap_frames, min_len=min_len, frame_start=frame_start,
                          frame_end=frame_end, gray_frames=gray_frames, appearance_threshold=appearance_threshold,
                          gray_scale=gray_scale)


def link_detections_many(frames: Mapping[int, Iterable[Box]], *, t_high: float, t_low: float,
                         gap_frames: int | None, min_len: int, frame_start: int | None = None,
                         frame_end: int | None = None, scene_breaks: Iterable[int] = (),
                         gray_frames: Mapping[int, np.ndarray] | None = None,
                         appearance_thresholds: Iterable[float | None] = (None,),
                         gray_scale: tuple[float, float] = (1.0, 1.0)) -> dict[float | None, dict[int, list[Box]]]:
    tracks, breaks = _build_tracks(frames, t_high=t_high, t_low=t_low, gap_frames=gap_frames, scene_breaks=scene_breaks)
    return _render_tracks_many(tracks, breaks, gap_frames=gap_frames, min_len=min_len, frame_start=frame_start,
                               frame_end=frame_end, gray_frames=gray_frames,
                               appearance_thresholds=appearance_thresholds, gray_scale=gray_scale)


def link_detections_tracked(frames: Mapping[int, Iterable[Box]], *, t_high: float, t_low: float,
                            gap_frames: int | None, min_len: int, frame_start: int,
                            frame_end: int, scene_breaks: Iterable[int] = (),
                            gray_frames: Mapping[int, np.ndarray] | None = None,
                            appearance_threshold: float | None = None,
                            gray_scale: tuple[float, float] = (1.0, 1.0)) -> dict[int, list[TrackedBox]]:
    """Render tracks while retaining detected/interpolated/held provenance."""
    tracks, breaks = _build_tracks(frames, t_high=t_high, t_low=t_low, gap_frames=gap_frames,
                                   scene_breaks=scene_breaks)
    output: dict[int, list[TrackedBox]] = {}
    for track_id, track in enumerate(tracks):
        if track["count"] < min_len:
            continue
        observed = sorted(track["boxes"])
        scene_end = min((b - 1 for b in breaks if b > track["scene_start"]), default=frame_end)
        lo = max(frame_start, track["scene_start"], observed[0] - gap_frames if gap_frames is not None else track["scene_start"])
        hi = min(frame_end, scene_end, observed[-1] + gap_frames if gap_frames is not None else scene_end)
        for index in range(lo, hi + 1):
            # observed[j - 1] < index <= observed[j]; bisect keeps hour-long tracks linear.
            j = bisect_left(observed, index)
            if index in track["boxes"]:
                box = track["boxes"][index]
                item = TrackedBox(box, "detected", box.score, track_id)
            elif index < observed[0] or index > observed[-1]:
                box = track["boxes"][observed[0] if index < observed[0] else observed[-1]]
                item = TrackedBox(Box(box.x1, box.y1, box.x2, box.y2), "held", None, track_id)
            else:
                left, right = observed[j - 1], observed[j]
                ratio = (index - left) / (right - left)
                a, b = track["boxes"][left], track["boxes"][right]
                box = Box(*(round(getattr(a, n) + ratio * (getattr(b, n) - getattr(a, n))) for n in ("x1", "y1", "x2", "y2")))
                item = TrackedBox(box, "interpolated", None, track_id)
            if item.source != "detected" and appearance_threshold is not None:
                anchor = min(observed[max(0, j - 1):j + 1], key=lambda i: abs(i - index))
                if _appearance_distance(index, item.box, anchor, track["boxes"][anchor], gray_frames, gray_scale) > appearance_threshold:
                    continue
            output.setdefault(index, []).append(item)
    return {index: sorted(items, key=lambda item: (item.box.x1, item.box.y1, item.track_id))
            for index, items in sorted(output.items())}


def interpolate_track_boxes(frames: Mapping[int, Iterable[Box]], *, fps: float,
                            gap_seconds: float, min_len: int) -> dict[int, list[Box]]:
    linked = link_detections(frames, t_high=0.0, t_low=0.0,
                             gap_frames=frames_for_gap(gap_seconds, fps), min_len=min_len)
    return linked


def select_temporal_parameters(rows: list[dict], *, recall_gate: float = .995,
                               false_positive_gate: float = .02) -> dict:
    required = {"t_high", "t_low", "gap_seconds", "min_len", "recall", "false_positive_frame_rate"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError("temporal rows must include all selection metrics")
    valid = [row for row in rows if row["false_positive_frame_rate"] < false_positive_gate]
    best = max(valid, key=lambda row: (row["recall"], -row["false_positive_frame_rate"], -row["gap_seconds"], -row["min_len"])) if valid else None
    minimum = min(rows, key=lambda row: (row["false_positive_frame_rate"], -row["recall"]))
    return {"best": best, "minimum_false_positive": minimum, "recall_gate": recall_gate,
            "false_positive_gate": false_positive_gate}
