"""P3 face tracking, evidence collection, and deterministic post-processing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from .detectors import create_detector
from .metrics import Box, iou
from .progress import report
from .recheck import (background_median, cache_key, cap_hold, chain, close_gaps,
                      c3_features, deficiency_requests, crop_box, recheck_frames,
                      restore_crop_box, scene_segments, uncovered_runs, TrackedBox)
from .tracking import link_detections_tracked

DELTA = 12
THETA = .95
EVIDENCE_DELTAS = (8, 12, 16)


def _scan_gray(video: Path):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps, width, height = (float(capture.get(cv2.CAP_PROP_FPS)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames, breaks, previous, index = {}, [], None, 0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
            if previous is not None and float(cv2.absdiff(gray, previous).mean()) > 30:
                breaks.append(index)
            frames[index], previous, index = gray, gray, index + 1
            report("gray", index, total)
    finally:
        capture.release()
    return frames, breaks, fps, width, height


def _save_atomic(path: Path, save) -> None:
    """Write through a temp file so a killed run never leaves a truncated cache."""
    part = path.with_name("part-" + path.name)
    save(part)
    part.replace(path)


def _gray_cache_path(cache: Path) -> Path:
    return cache.with_suffix(".gray.npz")


def _load_gray(video: Path, cache: Path | None = None):
    cache = Path(cache) if cache else None
    gray_path = _gray_cache_path(cache) if cache else None
    meta_path = cache.with_suffix(".gray.json") if cache else None
    legacy_meta = cache.with_suffix(".done") if cache else None
    if gray_path and gray_path.is_file() and ((meta_path and meta_path.is_file()) or (legacy_meta and legacy_meta.is_file())):
        with np.load(gray_path) as data:
            frames = {int(k[2:]): data[k] for k in data.files if k.startswith("f_")}
        meta = json.loads((meta_path if meta_path.is_file() else legacy_meta).read_text(encoding="utf-8"))
        return frames, meta["scene_breaks"], float(meta["fps"]), int(meta["width"]), int(meta["height"])
    result = _scan_gray(video)
    if gray_path and meta_path:
        frames, breaks, fps, width, height = result
        _save_atomic(gray_path, lambda part: np.savez_compressed(part, **{f"f_{i:06d}": value for i, value in frames.items()}))
        meta = json.dumps({"scene_breaks": breaks, "fps": fps, "width": width, "height": height})
        _save_atomic(meta_path, lambda part: part.write_text(meta, encoding="utf-8"))
    return result


def _cache_rows(cache: Path):
    rows, fps = {}, 0.0
    with cache.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line); fps = float(row.get("fps", fps))
                rows[int(row["frame"])] = [Box(*b) if isinstance(b, list) else Box(**b) for b in row["boxes"]]
    return fps, rows


def prepare(video: Path, cache: Path):
    fps, detections = _cache_rows(cache)
    gray, breaks, scanned_fps, width, height = _load_gray(video, cache)
    if len(detections) != len(gray):
        raise RuntimeError(f"cache frame count mismatch for {video.name}")
    tracked = link_detections_tracked(detections, t_high=.5, t_low=.3, gap_frames=None, min_len=10,
        frame_start=0, frame_end=len(detections) - 1, scene_breaks=breaks, gray_frames=gray,
        appearance_threshold=25, gray_scale=(width / 64, height / 36))
    return detections, tracked, breaks, fps or scanned_fps, width, height


def _evidence(video, detections, tracked, breaks, width, height, job_dir: Path, detector, label_frames=()):
    job_dir.mkdir(parents=True, exist_ok=True)
    gray, _, _, _, _ = _load_gray(Path(video), job_dir / "gray.cache")
    count = len(detections); picks = sorted(set(np.linspace(0, count - 1, min(200, count), dtype=int).tolist())) if count else []
    background_path = job_dir / "background.npy"
    if background_path.is_file():
        background = np.load(background_path)
    else:
        capture = cv2.VideoCapture(str(video)); full_gray = {}; index = 0
        try:
            while len(full_gray) < len(picks):
                ok, image = capture.read()
                if not ok: break
                if index in picks: full_gray[index] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                index += 1
                report("background", index, picks[-1] + 1)
        finally: capture.release()
        background = background_median(full_gray, detections, picks)
    if not background_path.is_file(): _save_atomic(background_path, lambda part: np.save(part, background))
    requests = {}
    for frame, values in tracked.items():
        for item in values:
            if not item.trusted or frame in set(label_frames):
                requests.setdefault(frame, {})[cache_key(frame, item.box)] = item.box
    for frame, prior in deficiency_requests(cap_hold(tracked, None), count):
        requests.setdefault(frame, {})[cache_key(frame, prior.box)] = prior.box
    store, done = job_dir / "evidence.jsonl", {}
    if store.is_file():
        text = store.read_text(encoding="utf-8")
        for line in text.splitlines():
            try:
                row = json.loads(line); done[row["key"]] = row
            except (ValueError, KeyError, TypeError):
                pass  # torn by a kill; recomputed below
        if text and not text.endswith("\n"):
            with store.open("a", encoding="utf-8") as stream:
                stream.write("\n")
    capture = cv2.VideoCapture(str(video)); index = 0
    # A crop detection costs about eight decoded frames; the estimate needs both.
    handled, work = 0, count + 8 * sum(key not in done for keys in requests.values() for key in keys)
    try:
        with store.open("a", encoding="utf-8") as stream:
            while index < count:
                ok, image = capture.read()
                if not ok: break
                for key, box in requests.get(index, {}).items():
                    if key in done: continue
                    crop = crop_box(box, width=width, height=height); found = []
                    if crop.x1 > crop.x0 and crop.y1 > crop.y0:
                        found = [restore_crop_box(x, crop) for x in detector.detect(image[crop.y0:crop.y1, crop.x0:crop.x1])]
                        found = [x for x in found if iou(x, box) >= .1]
                    row = {"key": key, "F": {str(delta): c3_features(image, box, background, delta).chalk_ratio for delta in EVIDENCE_DELTAS},
                           "boxes": [[x.x1, x.y1, x.x2, x.y2, x.score] for x in found]}
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n"); done[key] = row
                    handled += 1
                index += 1
                report("evidence", index + 8 * handled, work)
    finally: capture.release()
    return {k: {"F": {int(n): v for n, v in r["F"].items()}, "boxes": [Box(*b) for b in r["boxes"]]} for k, r in done.items()}, background


def evidence(video, detections, tracked, breaks, fps, width, height, job_dir, detector, label_frames=()):
    """Collect (or reuse) the P3 evidence request set and crop detections."""
    del fps
    return _evidence(video, detections, tracked, breaks, width, height, Path(job_dir), detector, label_frames)


def extend(video: Path, final, count, segments, detector, background, *, delta=DELTA, theta=THETA):
    # Head-turn extension follows a neighbouring track using crop re-detection.
    result = {f: list(v) for f, v in final.items()}; height, width = background.shape
    capture = cv2.VideoCapture(str(video)); position = 0
    try:
        for first, last in uncovered_runs(final, count):
            segment = next((s for s in segments if s[0] <= first <= s[1]), None)
            if segment is None: continue
            lo, hi = segment; walks = []
            for edge, frames in ((first - 1, list(range(first, min(last, hi) + 1))[:180]), (last + 1, list(range(last, max(first, lo) - 1, -1))[:180])):
                if lo <= edge <= hi:
                    walks += [(seed, frames, crop_box(seed.box, width=width, height=height, factor=6)) for seed in final.get(edge, ()) if seed.box.y2 < 900]
            if not walks: continue
            images = [dict() for _ in walks]; end = max(max(w[1]) for w in walks)
            while position <= end:
                ok, image = capture.read()
                if not ok: break
                for n, (_, frames, area) in enumerate(walks):
                    if position in frames: images[n][position] = image[area.y0:area.y1, area.x0:area.x1].copy()
                position += 1
                report("extend", position, count)
            for n, (seed, frames, area) in enumerate(walks):
                def detect(frame, previous):
                    image = images[n].get(frame)
                    if image is None: return None
                    local = Box(previous.x1-area.x0, previous.y1-area.y0, previous.x2-area.x0, previous.y2-area.y0)
                    window = crop_box(local, width=image.shape[1], height=image.shape[0])
                    if window.x1 <= window.x0 or window.y1 <= window.y0: return None
                    boxes = [restore_crop_box(restore_crop_box(b, window), area) for b in detector.detect(image[window.y0:window.y1, window.x0:window.x1])]
                    boxes = [b for b in boxes if iou(b, previous) >= .1 and .25 <= b.area / seed.box.area <= 2]
                    best = max(boxes, key=lambda b: b.score, default=None)
                    if best is None: return None
                    cx, cy = (best.x1+best.x2)/2, (best.y1+best.y2)/2; hw = max(best.x2-best.x1, seed.box.x2-seed.box.x1)/2; hh = max(best.y2-best.y1, seed.box.y2-seed.box.y1)/2
                    return Box(round(cx-hw), round(cy-hh), round(cx+hw), round(cy+hh), best.score)
                for frame, box in chain(seed.box, frames, detect):
                    image = images[n].get(frame)
                    if image is not None and c3_features(image, Box(box.x1-area.x0, box.y1-area.y0, box.x2-area.x0, box.y2-area.y0), background[area.y0:area.y1, area.x0:area.x1], delta).chalk_ratio < theta and not any(iou(box, x.box) >= .5 for x in result.get(frame, ())):
                        result.setdefault(frame, []).append(TrackedBox(box, "extended", None, seed.track_id))
    finally: capture.release()
    return dict(sorted(result.items()))


def build_faces(video: str | Path, detections: Mapping[int, list[Box]], job_dir: str | Path, *, detector=None, model=None, label_frames: Sequence[int] = ()):
    source, root = Path(video), Path(job_dir)
    root.mkdir(parents=True, exist_ok=True)
    gray, breaks, _, width, height = _load_gray(source, root / "gray.cache")
    tracked = link_detections_tracked(detections, t_high=.5, t_low=.3, gap_frames=None, min_len=10,
        frame_start=0, frame_end=max(0, len(detections)-1), scene_breaks=breaks, gray_frames=gray,
        appearance_threshold=25, gray_scale=(width / 64, height / 36))
    if detector is None:
        if model is None: raise ValueError("model is required when detector is not supplied")
        detector = create_detector(model, provider="cpu", long_side=640, confidence=.1)
    proof, background = _evidence(source, detections, tracked, breaks, width, height, root, detector, label_frames)
    final, rejected = recheck_frames(tracked, proof, delta=DELTA, theta=THETA, segments=scene_segments(len(detections), breaks), frame_count=len(detections))
    skip = {(x["frame"], x["track_id"]) for x in rejected}
    final = close_gaps(final, skip=skip)
    final = extend(source, final, len(detections), scene_segments(len(detections), breaks), detector, background)
    return close_gaps(final, skip=skip), rejected


def faces_json(faces: Mapping[int, Sequence[TrackedBox]]):
    return {str(f): [{"box": [x.box.x1, x.box.y1, x.box.x2, x.box.y2], "source": x.source, "track_id": x.track_id, "score": x.score} for x in values] for f, values in faces.items()}
