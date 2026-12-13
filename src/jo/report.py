"""Review reports and validated manual corrections for rendered face boxes."""
from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
from typing import Mapping

import cv2

from .metrics import Box, iou
from .mosaic import build_frame_boxes

_REASONS = ("removed", "lost", "extended", "held", "interpolated", "low_score")
_ALLOWED_MANUAL = {"input_sha256", "faces_sha256", "add", "remove", "approved"}


def _as_box(value) -> Box:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(isinstance(x, bool) or not isinstance(x, int) for x in value):
        raise ValueError("box must contain four integers")
    x1, y1, x2, y2 = value
    if x1 >= x2 or y1 >= y2:
        raise ValueError("box coordinates must satisfy x1<x2 and y1<y2")
    return Box(x1, y1, x2, y2)


def _validate_entries(entries, frame_count: int, width: int, height: int, name: str) -> list[dict]:
    if not isinstance(entries, list):
        raise ValueError(f"{name} must be a list")
    validated = []
    for item in entries:
        if not isinstance(item, Mapping) or set(item) != {"from", "to", "box"}:
            raise ValueError(f"{name} entries must contain from, to, box")
        first, last = item["from"], item["to"]
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (first, last)) or first < 0 or first > last or last >= frame_count:
            raise ValueError(f"{name} frame range is invalid")
        box = _as_box(item["box"])
        if box.x2 <= 0 or box.y2 <= 0 or box.x1 >= width or box.y1 >= height:
            raise ValueError(f"{name} box must overlap the frame")
        validated.append({"from": first, "to": last, "box": list(item["box"])})
    return validated


def load_manual(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read manual corrections: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("manual corrections must be an object")
    unknown = set(value) - _ALLOWED_MANUAL
    if unknown:
        raise ValueError(f"unknown manual keys: {sorted(unknown)}")
    if not isinstance(value.get("input_sha256"), str) or not isinstance(value.get("faces_sha256"), str):
        raise ValueError("manual input_sha256 and faces_sha256 are required")
    if not isinstance(value.get("approved"), bool):
        raise ValueError("manual approved must be boolean")
    if not isinstance(value.get("add", []), list) or not isinstance(value.get("remove", []), list):
        raise ValueError("manual add/remove must be lists")
    return {"input_sha256": value["input_sha256"], "faces_sha256": value["faces_sha256"],
            "add": value.get("add", []), "remove": value.get("remove", []), "approved": value["approved"]}


def corrections_sha(manual: Mapping) -> str:
    payload = json.dumps({"add": manual.get("add", []), "remove": manual.get("remove", [])}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apply_corrections(faces: Mapping, manual: Mapping, frame_count: int, width: int, height: int) -> dict[int, list[dict]]:
    if not isinstance(manual, Mapping):
        raise ValueError("manual corrections must be an object")
    unknown = set(manual) - _ALLOWED_MANUAL
    if unknown:
        raise ValueError(f"unknown manual keys: {sorted(unknown)}")
    add = _validate_entries(manual.get("add", []), frame_count, width, height, "add")
    remove = _validate_entries(manual.get("remove", []), frame_count, width, height, "remove")
    cleaned = {int(frame): [dict(item) for item in values] for frame, values in faces.items()}
    for item in remove:
        target = _as_box(item["box"])
        for frame in range(item["from"], item["to"] + 1):
            cleaned[frame] = [face for face in cleaned.get(frame, []) if iou(_as_box(face["box"]), target) < .5]
    # Reuse the established manual path, including its validation and provenance fields.
    return build_frame_boxes(cleaned, add, frame_count=frame_count, width=width, height=height)


def _event_reason(item: Mapping) -> str | None:
    source = item.get("source")
    if source in {"extended", "held", "interpolated"}:
        return source
    if source in {"detected", "redetected"} and item.get("score") is not None and item["score"] < .5:
        return "low_score"
    return None


def _merge(events: list[dict], *, fps: float, frame_count: int) -> list[dict]:
    del fps, frame_count
    result: list[dict] = []
    order = {reason: index for index, reason in enumerate(_REASONS)}
    for event in sorted(events, key=lambda x: (x["start"], x["end"], order.get(x["reasons"][0], 99))):
        match = next((span for span in result if span.get("bottom") == event.get("bottom") and event["start"] - span["end"] - 1 <= 30
                      and iou(_as_box(span["box"]), _as_box(event["box"])) >= .1), None)
        if match:
            match["end"] = max(match["end"], event["end"])
            match["box"] = [min(match["box"][0], event["box"][0]), min(match["box"][1], event["box"][1]),
                            max(match["box"][2], event["box"][2]), max(match["box"][3], event["box"][3])]
            match["reasons"] = sorted(set(match["reasons"] + event["reasons"]), key=order.get)
        else:
            result.append(event)
    return sorted(result, key=lambda x: (bool(x.get("bottom")), order.get(x["reasons"][0], 99), -(x["end"] - x["start"] + 1), x["start"]))


def suspect_spans(faces: Mapping, rejected: list[Mapping], frame_count: int, fps: float, scene_breaks=()) -> list[dict]:
    events = []
    by_frame = {int(frame): list(items) for frame, items in faces.items()}
    for frame, items in by_frame.items():
        for item in items:
            reason = _event_reason(item)
            if reason:
                events.append({"start": frame, "end": frame, "reasons": [reason], "box": list(item["box"]),
                               "bottom": item["box"][1] >= 900})
    for item in rejected:
        if not all(key in item for key in ("frame", "box")):
            continue
        frame, target = int(item["frame"]), _as_box(item["box"])
        if not any(frame in by_frame and iou(_as_box(face["box"]), target) >= .1 for face in by_frame.get(frame, ())):
            events.append({"start": frame, "end": frame, "reasons": ["removed"], "box": list(item["box"]), "bottom": target.y1 >= 900})
    breaks = {int(value) for value in scene_breaks}
    for frame in range(1, frame_count):
        if frame in breaks:
            continue
        prior = [item for item in by_frame.get(frame - 1, ()) if item["box"][1] < 900]
        for item in prior:
            target = _as_box(item["box"])
            if not any(iou(target, _as_box(current["box"])) >= .1 for current in by_frame.get(frame, ())):
                end = min(frame_count - 1, frame + max(1, round(fps)) - 1)
                events.append({"start": frame, "end": end, "reasons": ["lost"], "box": list(item["box"]), "bottom": False})
    return _merge(events, fps=fps, frame_count=frame_count)


def _thumbnail(image, boxes: list[list[int]], frame_index: int) -> str:
    """Crop twice the size of `boxes` around them and outline each one."""
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    width, height = image.shape[1], image.shape[0]
    cx, cy, half_w, half_h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)
    left, top = max(0, round(cx - half_w)), max(0, round(cy - half_h))
    right, bottom = min(width, round(cx + half_w)), min(height, round(cy + half_h))
    crop = image[top:bottom, left:right].copy()
    for a, b, c, d in boxes:
        cv2.rectangle(crop, (a - left, b - top), (c - left, d - top), (0, 0, 255), 2)
    ok, encoded = cv2.imencode(".jpg", crop)
    if not ok:
        raise RuntimeError(f"could not encode report frame {frame_index}")
    return base64.b64encode(encoded).decode("ascii")


def _picks(span: Mapping) -> list[int]:
    return sorted({span["start"], (span["start"] + span["end"]) // 2, span["end"]})


def write_report(path: str | Path, video_path: str | Path, spans: list[dict], stats: Mapping,
                 boxes: Mapping[int, list[Mapping]] | None = None) -> Path:
    path, video_path = Path(path), Path(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open report video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 1.0)
        wanted: dict[int, list[int]] = {}
        for number, span in enumerate(spans):
            for frame in _picks(span):
                wanted.setdefault(frame, []).append(number)
        # Only the encoded thumbnails are kept: full frames would be gigabytes on an hour-long video.
        images: list[dict[int, str]] = [{} for _ in spans]
        frame_index = 0
        while wanted:
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"could not read report frame {min(wanted)}")
            for number in wanted.pop(frame_index, ()):
                union = _as_box(spans[number]["box"])
                here = [item["box"] for item in (boxes or {}).get(frame_index, ()) if iou(_as_box(item["box"]), union) > 0]
                images[number][frame_index] = _thumbnail(image, here or [spans[number]["box"]], frame_index)
            frame_index += 1
        cards = [{"span": span, "picks": _picks(span), "images": [images[n][f] for f in _picks(span)]}
                 for n, span in enumerate(spans)]
    finally:
        capture.release()
    safe_name = html.escape(video_path.name)
    stats_json = html.escape(json.dumps(dict(stats), ensure_ascii=False, sort_keys=True))
    lines = ["<!doctype html><meta charset='utf-8'><title>검수 보고서</title>",
             f"<h1>{safe_name}</h1>",
             "<p>한 번도 검출되지 않은 얼굴은 이 목록에 없을 수 있다. 승인 전에 출력 영상을 끝까지 볼 것.</p>",
             f"<pre>{stats_json}</pre>"]
    for card in cards:
        span = card["span"]
        start = span["start"] / fps
        end = span["end"] / fps
        snippet = {"input_sha256": stats.get("input_sha256", ""), "faces_sha256": stats.get("faces_sha256", ""),
                   "add": [{"from": span["start"], "to": span["end"], "box": span["box"]}], "remove": [], "approved": False}
        imgs = "".join(f"<img alt='frame {frame}' src='data:image/jpeg;base64,{data}'>" for frame, data in zip(card["picks"], card["images"]))
        lines.append(f"<section><h2>{start//60:02.0f}:{start%60:05.2f}–{end//60:02.0f}:{end%60:05.2f} · frames {span['start']}–{span['end']}</h2>"
                     f"<p>{html.escape(', '.join(span['reasons']))}</p>{imgs}<pre>{html.escape(json.dumps(snippet, ensure_ascii=False, indent=2))}</pre></section>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
