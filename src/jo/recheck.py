"""P3 v2 provenance-aware tracking and conservative second-pass recheck."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from .metrics import Box, iou


@dataclass(frozen=True)
class TrackedBox:
    box: Box
    source: str
    score: float | None
    track_id: int

    @property
    def trusted(self) -> bool:
        return self.source == "detected" and self.score is not None and self.score >= .5 or \
            self.source == "redetected" and self.score is not None and self.score >= .5


@dataclass(frozen=True)
class Crop:
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass(frozen=True)
class C3Features:
    chalk_ratio: float
    background_ratio: float
    skin_ratio: float


def crop_box(box: Box, *, width: int, height: int, factor: float = 2.0) -> Crop:
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    half_w, half_h = (box.x2 - box.x1) * factor / 2, (box.y2 - box.y1) * factor / 2
    return Crop(max(0, round(cx - half_w)), max(0, round(cy - half_h)),
                min(width, round(cx + half_w)), min(height, round(cy + half_h)))


def restore_crop_box(local: Box, crop: Crop) -> Box:
    return Box(local.x1 + crop.x0, local.y1 + crop.y0, local.x2 + crop.x0, local.y2 + crop.y0, local.score)


def scene_segments(frame_count: int, breaks: Iterable[int]) -> list[tuple[int, int]]:
    points = sorted({int(x) for x in breaks if 0 < int(x) < frame_count})
    starts = [0] + points
    ends = [x - 1 for x in points] + [frame_count - 1]
    return list(zip(starts, ends))


def background_median(gray_frames: Mapping[int, np.ndarray], detections: Mapping[int, Sequence[Box]],
                     sample_indices: Sequence[int], rows_per_chunk: int = 90) -> np.ndarray:
    """Per-pixel median with 3x detection areas removed; chunked to keep memory low."""
    if not sample_indices:
        raise ValueError("at least one background sample is required")
    height, width = gray_frames[sample_indices[0]].shape[:2]
    masks = np.ones((len(sample_indices), height, width), dtype=bool)
    for n, index in enumerate(sample_indices):
        for box in detections.get(index, ()):
            if box.score < .3:
                continue
            area = crop_box(box, width=width, height=height, factor=3)
            masks[n, area.y0:area.y1, area.x0:area.x1] = False
    result = np.empty((height, width), np.float32)
    for y in range(0, height, rows_per_chunk):
        stack = np.stack([gray_frames[i][y:y + rows_per_chunk] for i in sample_indices]).astype(np.float32)
        stack[~masks[:, y:y + rows_per_chunk]] = np.nan
        empty = np.isnan(stack).all(axis=0)
        stack[0][empty] = -1
        result[y:y + rows_per_chunk] = np.nanmedian(stack, axis=0)
    return result


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] < 25) | (hsv[..., 0] > 160)) & (hsv[..., 1] > 35) & (hsv[..., 2] > 50)


def c3_features(bgr: np.ndarray, box: Box, bg: np.ndarray, delta: int) -> C3Features:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = max(0, box.x1), max(0, box.y1), min(w, box.x2), min(h, box.y2)
    if x1 >= x2 or y1 >= y2:
        return C3Features(0.0, 0.0, 0.0)
    region = bgr[y1:y2, x1:x2]
    gray = (region if region.ndim == 2 else cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    bg_crop = bg[y1:y2, x1:x2]
    valid_bg = bg_crop >= 0
    close = np.abs(gray - bg_crop) <= delta
    return C3Features(float(close.mean()), float((close & valid_bg).mean()),
                      float(_skin_mask(bgr[y1:y2, x1:x2]).mean()))


def should_reject(item: TrackedBox, *, redetected: bool, c1: bool, c2_excess: bool,
                  features: C3Features, delta: int, theta: float) -> bool:
    if item.trusted or redetected:
        return False
    c3_empty = item.box.y2 < 900 and features.chalk_ratio >= theta
    return not redetected and (c3_empty or (item.source == "detected" and c1 and c2_excess))


def count_scene_boxes(frame: int, boxes_by_frame: Mapping[int, Sequence[TrackedBox]],
                      segment: tuple[int, int], window: int = 30) -> float:
    lo, hi = segment
    values = [len(boxes_by_frame.get(i, ())) for i in range(max(lo, frame - window), min(hi, frame + window) + 1) if i != frame]
    return float(np.median(values)) if values else 0.0


def c1_suspect(current: TrackedBox, previous: TrackedBox | None) -> bool:
    if previous is None:
        return False
    a, b = current.box, previous.box
    ac = ((a.x1 + a.x2) / 2, (a.y1 + a.y2) / 2)
    bc = ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)
    distance = ((ac[0] - bc[0]) ** 2 + (ac[1] - bc[1]) ** 2) ** .5
    ratio = a.area / b.area if b.area else float("inf")
    return distance > .5 * max(a.x2 - a.x1, a.y2 - a.y1) or not .5 <= ratio <= 2


def cache_key(frame: int, box: Box) -> str:
    return f"{frame}:{box.x1},{box.y1},{box.x2},{box.y2}"


def cap_hold(items: Mapping[int, Sequence[TrackedBox]], cap_frames: int | None) -> dict[int, list[TrackedBox]]:
    """Drop held/interpolated boxes farther than cap_frames from a detection of the same track."""
    if cap_frames is None:
        return {f: list(v) for f, v in items.items()}
    seen: dict[int, list[int]] = {}
    for frame, values in items.items():
        for item in values:
            if item.source == "detected":
                seen.setdefault(item.track_id, []).append(frame)
    seen = {k: np.asarray(sorted(v)) for k, v in seen.items()}
    result = {}
    for frame, values in items.items():
        kept = []
        for item in values:
            near = seen[item.track_id]
            n = int(np.searchsorted(near, frame))
            distance = min(abs(int(near[m]) - frame) for m in (n - 1, n) if 0 <= m < len(near))
            if distance <= cap_frames:
                kept.append(item)
        if kept:
            result[frame] = kept
    return result


def deficiency_requests(items: Mapping[int, Sequence[TrackedBox]], frame_count: int) -> list[tuple[int, TrackedBox]]:
    """(frame, previous box) for every track present at frame-1 and absent at frame."""
    result = []
    for frame in sorted({f + 1 for f in items if f + 1 < frame_count}):
        here = {x.track_id for x in items.get(frame, ())}
        result.extend((frame, x) for x in items[frame - 1] if x.track_id not in here)
    return result


def recheck_frames(items: Mapping[int, Sequence[TrackedBox]], evidence: Mapping[str, Mapping], *, delta: int,
                   theta: float, segments: Sequence[tuple[int, int]], frame_count: int,
                   window: int = 30) -> tuple[dict[int, list[TrackedBox]], list[dict]]:
    """Apply the plan's single removal formula, then restore vanished boxes that redetect."""
    counts = np.zeros(frame_count)
    for frame, values in items.items():
        counts[frame] = len(values)
    previous: dict[int, TrackedBox] = {}
    output: dict[int, list[TrackedBox]] = {}
    rejected: list[dict] = []
    for frame in sorted(items):
        lo, hi = next(s for s in segments if s[0] <= frame <= s[1])
        around = np.concatenate([counts[max(lo, frame - window):frame], counts[frame + 1:min(hi, frame + window) + 1]])
        excess = around.size > 0 and len(items[frame]) > float(np.median(around))
        for item in items[frame]:
            c1 = c1_suspect(item, previous.get(item.track_id))
            if item.source == "detected":
                previous[item.track_id] = item
            if item.trusted:
                output.setdefault(frame, []).append(item)
                continue
            found = evidence[cache_key(frame, item.box)]
            ratio = found["F"].get(delta, 0.0)
            success = any(iou(x, item.box) >= .1 for x in found["boxes"])
            if should_reject(item, redetected=success, c1=c1, c2_excess=excess,
                             features=C3Features(ratio, ratio, 0.0), delta=delta, theta=theta):
                rejected.append({"frame": frame, "track_id": item.track_id, "source": item.source,
                                 "box": [item.box.x1, item.box.y1, item.box.x2, item.box.y2], "F": round(ratio, 3),
                                 "reason": "c3_empty" if ratio >= theta and item.box.y2 < 900 else "c1_c2_excess"})
            else:
                output.setdefault(frame, []).append(item)
    for frame, prior in deficiency_requests(items, frame_count):
        if any(lo == frame for lo, _ in segments):
            continue
        for found in evidence[cache_key(frame, prior.box)]["boxes"]:
            if not any(iou(found, x.box) >= .5 for x in output.get(frame, ())):
                output.setdefault(frame, []).append(TrackedBox(found, "redetected", found.score, prior.track_id))
                break
    return dict(sorted(output.items())), rejected


def close_gaps(items: Mapping[int, Sequence[TrackedBox]], limit: int = 15,
               skip: frozenset | set = frozenset()) -> dict[int, list[TrackedBox]]:
    """Interpolate same-track holes of at most `limit` frames, except (frame, track_id) pairs in `skip`."""
    tracks: dict[int, dict[int, Box]] = {}
    for frame, values in items.items():
        for item in values:
            tracks.setdefault(item.track_id, {})[frame] = item.box
    result = {f: list(v) for f, v in items.items()}
    for track_id, boxes in tracks.items():
        frames = sorted(boxes)
        for left, right in zip(frames, frames[1:]):
            if not 1 < right - left <= limit + 1:
                continue
            a, b = boxes[left], boxes[right]
            for frame in range(left + 1, right):
                if (frame, track_id) in skip:
                    continue
                ratio = (frame - left) / (right - left)
                box = Box(*(round(getattr(a, n) + ratio * (getattr(b, n) - getattr(a, n)))
                            for n in ("x1", "y1", "x2", "y2")))
                result.setdefault(frame, []).append(TrackedBox(box, "interpolated", None, track_id))
    return dict(sorted(result.items()))


def uncovered_runs(items: Mapping[int, Sequence[TrackedBox]], frame_count: int,
                   low_y: int = 900) -> list[tuple[int, int]]:
    """Inclusive frame runs with no box above the student row."""
    runs: list[tuple[int, int]] = []
    for frame in range(frame_count):
        if any(x.box.y2 < low_y for x in items.get(frame, ())):
            continue
        if runs and runs[-1][1] == frame - 1:
            runs[-1] = (runs[-1][0], frame)
        else:
            runs.append((frame, frame))
    return runs


def chain(seed: Box, frames: Sequence[int], detect, misses: int = 6, pad: int = 30) -> list[tuple[int, Box]]:
    """Walk `frames` away from a known box, re-detecting from the previous one.

    After `misses` consecutive failures stop searching. The last found box is still held
    for up to `pad` frames past the last success, so a turning head stays covered.
    """
    result, last, last_hit, failed = [], seed, -1, 0
    for n, frame in enumerate(frames):
        found = detect(frame, last) if failed < misses else None
        if found is not None:
            last, last_hit, failed = found, n, 0
        else:
            failed += 1
            if failed >= misses and n - last_hit > pad:
                break
        result.append((frame, last))
    return result
