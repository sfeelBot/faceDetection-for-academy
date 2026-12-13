"""Face-box validation, temporal smoothing, and memory-bounded mosaic rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np


def _coordinates(item: Mapping) -> list[int]:
    values = item.get("box")
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("coordinates must contain four integers")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("coordinates must contain four integers")
    x1, y1, x2, y2 = values
    if x1 >= x2 or y1 >= y2:
        raise ValueError("coordinates must satisfy x1<x2 and y1<y2")
    return list(values)


def validate_boxes(frames: Mapping, *, frame_count: int, width: int, height: int) -> None:
    if not frames:
        raise ValueError("faces.json is empty")
    for key, values in frames.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError("frame keys must be integers") from exc
        if str(index) != str(key) and not isinstance(key, int):
            raise ValueError("frame keys must be integers")
        if index < 0 or index >= frame_count:
            raise ValueError("frame index out of range")
        if not isinstance(values, list):
            raise ValueError("frame boxes must be a list")
        for item in values:
            if not isinstance(item, Mapping):
                raise ValueError("box entries must be objects")
            x1, y1, x2, y2 = _coordinates(item)
            if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
                raise ValueError("box must overlap the frame")


def _copy_item(item: Mapping, box: Iterable[int], *, source: str | None = None, track_id=None) -> dict:
    result = dict(item)
    result["box"] = list(box)
    if source is not None:
        result["source"] = source
    if track_id is not None:
        result["track_id"] = track_id
    return result


def load_boxes(path: str | Path, *, frame_count: int, width: int, height: int) -> dict[int, list[dict]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read faces.json: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("faces.json must be an object keyed by frame")
    validate_boxes(payload, frame_count=frame_count, width=width, height=height)
    return {int(key): [dict(item) for item in values] for key, values in payload.items()}


def _manual_boxes(manual: list[dict], *, frame_count: int, width: int, height: int) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = {}
    if not isinstance(manual, list):
        raise ValueError("manual input must be a list")
    for number, item in enumerate(manual):
        if not isinstance(item, Mapping) or not isinstance(item.get("from"), int) or isinstance(item.get("from"), bool):
            raise ValueError("manual from/to must be inclusive integers")
        first, last = item["from"], item.get("to")
        if not isinstance(last, int) or isinstance(last, bool) or first < 0 or first > last or last >= frame_count:
            raise ValueError("manual from/to range is invalid")
        box = _coordinates(item)
        if box[2] <= 0 or box[3] <= 0 or box[0] >= width or box[1] >= height:
            raise ValueError("box must overlap the frame")
        for frame in range(first, last + 1):
            result.setdefault(frame, []).append(_copy_item(item, box, source="manual", track_id=-(number + 1)))
    return result


def build_frame_boxes(faces: Mapping, manual: list[dict] | None, *, frame_count: int, width: int, height: int) -> dict[int, list[dict]]:
    validate_boxes(faces, frame_count=frame_count, width=width, height=height)
    result = {int(key): [dict(item) for item in values] for key, values in faces.items()}
    if manual:
        for frame, values in _manual_boxes(manual, frame_count=frame_count, width=width, height=height).items():
            result.setdefault(frame, []).extend(values)
    return result


def smooth_boxes(frames: Mapping[int, list[dict]], *, radius: int = 3) -> dict[int, list[dict]]:
    """Average boxes by track within each contiguous run; preserve the union."""
    result = {frame: [dict(item) for item in values] for frame, values in frames.items()}
    groups: dict[object, list[tuple[int, int, dict]]] = {}
    for frame, values in frames.items():
        for position, item in enumerate(values):
            if item.get("source") == "manual":
                continue
            groups.setdefault(item.get("track_id"), []).append((frame, position, item))
    for entries in groups.values():
        entries.sort()
        runs: list[list[tuple[int, int, dict]]] = []
        for entry in entries:
            if not runs or entry[0] > runs[-1][-1][0] + 1:
                runs.append([])
            runs[-1].append(entry)
        for run in runs:
            for frame, position, item in run:
                nearby = [x for x in run if abs(x[0] - frame) <= radius]
                coords = np.asarray([x[2]["box"] for x in nearby], dtype=float).mean(axis=0)
                averaged = [int(round(value)) for value in coords]
                original = item["box"]
                union = [min(original[0], averaged[0]), min(original[1], averaged[1]),
                         max(original[2], averaged[2]), max(original[3], averaged[3])]
                result[frame][position] = _copy_item(item, union)
    return result


STYLES = ("mosaic", "blur")


def _obscured(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, max_grid: int, style: str) -> np.ndarray:
    """The region reduced to at most `max_grid` cells a side; blur only changes how those cells are drawn."""
    crop = image[y1:y2, x1:x2]
    long_side = max(crop.shape[:2])
    scale = min(1.0, max_grid / long_side)
    small = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    size = (crop.shape[1], crop.shape[0])
    if style == "mosaic":
        return cv2.resize(small, size, interpolation=cv2.INTER_NEAREST)
    # Built from the cells alone, never from the original pixels, so it hides as much as the mosaic.
    # Blurred at 8 pixels a cell (sigma half a cell), so the cost does not grow with the size of the face.
    soft = cv2.resize(small, (small.shape[1] * 8, small.shape[0] * 8), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(cv2.GaussianBlur(soft, (0, 0), 4), size, interpolation=cv2.INTER_LINEAR)


def apply_mosaic(frame: np.ndarray, boxes: Iterable[Mapping], *, max_grid: int = 8, style: str = "mosaic") -> np.ndarray:
    if style not in STYLES:
        raise ValueError("style must be mosaic or blur")
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a uint8 BGR image")
    output = frame.copy()
    height, width = frame.shape[:2]
    # Smallest first, so an enclosing box has the last word.
    for item in sorted(boxes, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])):
        x1, y1, x2, y2 = _coordinates(item)
        box_w, box_h = x2 - x1, y2 - y1
        ex1, ey1 = x1 - 0.25 * box_w, y1 - 0.25 * box_h
        ex2, ey2 = x2 + 0.25 * box_w, y2 + 0.25 * box_h
        rx1, ry1, rx2, ry2 = max(0, int(np.floor(ex1))), max(0, int(np.floor(ey1))), min(width, int(np.ceil(ex2))), min(height, int(np.ceil(ey2)))
        if rx1 >= rx2 or ry1 >= ry2:
            continue
        mosaic = _obscured(frame, rx1, ry1, rx2, ry2, max_grid, style)
        yy, xx = np.ogrid[ry1:ry2, rx1:rx2]
        cx, cy = (ex1 + ex2) / 2, (ey1 + ey2) / 2
        radius_x, radius_y = (ex2 - ex1) / 2, (ey2 - ey1) / 2
        ellipse = ((xx - cx) / radius_x) ** 2 + ((yy - cy) / radius_y) ** 2
        feather = max(ex2 - ex1, ey2 - ey1) * 0.08
        distance = np.sqrt(np.maximum(ellipse, 0)) - 1.0
        alpha = np.clip(1.0 - distance * max(radius_x, radius_y) / max(feather, 1.0), 0, 1)
        ox1, oy1, ox2, oy2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        alpha[oy1 - ry1:oy2 - ry1, ox1 - rx1:ox2 - rx1] = 1.0
        blended = mosaic.astype(np.float32) * alpha[..., None] + output[ry1:ry2, rx1:rx2].astype(np.float32) * (1 - alpha[..., None])
        output[ry1:ry2, rx1:rx2] = np.rint(blended).astype(np.uint8)
    return output
