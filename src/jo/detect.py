"""Deterministic, resumable first-pass face detection."""

from __future__ import annotations

import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Iterable

import cv2

from .detectors import create_detector
from .frames import probe_frames
from .metrics import Box
from .progress import report

CHUNK_FRAMES = 1800
_tick = None  # called once per detected frame


def _count_into(counter) -> None:
    """Pool initializer: workers count frames; only the parent can print to the window."""
    global _tick

    def tick():
        with counter.get_lock():
            counter.value += 1
    _tick = tick


def _row(frame: int, boxes: Iterable[Box]) -> dict:
    return {"frame": frame, "boxes": [[b.x1, b.y1, b.x2, b.y2, b.score] for b in boxes]}


def _write_detection_chunk(job_dir: Path, start: int, count: int, detections: dict[int, list[Box]]) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    part = job_dir / f"det_{start:08d}.jsonl.part"
    destination = job_dir / f"det_{start:08d}.jsonl"
    marker = job_dir / f"det_{start:08d}.done"
    part.unlink(missing_ok=True)
    with part.open("w", encoding="utf-8", newline="\n") as stream:
        for frame in range(start, start + count):
            stream.write(json.dumps(_row(frame, detections.get(frame, ())), separators=(",", ":")) + "\n")
    payload = part.read_bytes()
    part.replace(destination)
    marker.write_text(json.dumps({"start": start, "count": count, "sha256": hashlib.sha256(payload).hexdigest()},
                                 separators=(",", ":")), encoding="utf-8")


def _valid_chunk(job_dir: Path, start: int, count: int) -> bool:
    path = job_dir / f"det_{start:08d}.jsonl"
    marker = job_dir / f"det_{start:08d}.done"
    try:
        payload = path.read_bytes()
        info = json.loads(marker.read_text(encoding="utf-8"))
        return info == {"start": start, "count": count, "sha256": hashlib.sha256(payload).hexdigest()} and len(payload.splitlines()) == count
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def load_detection_chunks(job_dir: Path, frame_count: int) -> dict[int, list[Box]] | None:
    result: dict[int, list[Box]] = {}
    for start in range(0, frame_count, CHUNK_FRAMES):
        count = min(CHUNK_FRAMES, frame_count - start)
        if not _valid_chunk(job_dir, start, count):
            return None
        for line in (job_dir / f"det_{start:08d}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["frame"] in result:
                raise ValueError("duplicate detection frame")
            result[int(row["frame"])] = [Box(*values) for values in row["boxes"]]
    return result if set(result) == set(range(frame_count)) else None


def _session_factory(threads: int):
    """ONNX session limited to `threads`, so parallel workers do not fight over cores."""
    def build(model, providers):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        return ort.InferenceSession(model, sess_options=options, providers=providers)
    return build


def _detect_group(video: str, model: str, job_dir: str, chunks: list[tuple[int, int]], threads: int,
                  every: int = 1) -> None:
    """Detect ascending chunks with one capture, so earlier frames are decoded once, not once per chunk."""
    detector = create_detector(model, provider="cpu", long_side=1280, confidence=.05,
                               session_factory=_session_factory(threads))
    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    position = 0
    try:
        for start, count in chunks:
            # Sequential decode only: seeking in H.264 may land on a neighbouring frame.
            while position < start:
                if not capture.grab():
                    raise RuntimeError("video ended before detection chunk")
                position += 1
            result: dict[int, list[Box]] = {}
            for frame in range(start, start + count):
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"video ended at frame {frame}")
                # Skipped frames stay empty; tracking interpolates and the second pass re-checks them.
                result[frame] = detector.detect(image) if frame % every == 0 else []
                position += 1
                if _tick:
                    _tick()
            _write_detection_chunk(Path(job_dir), start, count, result)
    finally:
        capture.release()


def detect_video(video: str | Path, job_dir: str | Path, *, model: str | Path, workers: int = 1,
                 every: int = 1) -> dict[int, list[Box]]:
    """Detect every frame, checkpointing 1800-frame JSONL chunks.

    Existing chunks are accepted only when their completion marker and hash agree.
    ``workers`` is intentionally bounded to a positive process count.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    source, root = Path(video), Path(job_dir)
    frame_count = len(probe_frames(source))
    jobs = [(start, min(CHUNK_FRAMES, frame_count - start)) for start in range(0, frame_count, CHUNK_FRAMES)]
    threads = max(1, (os.cpu_count() or 1) // workers)
    pending = [(start, count) for start, count in jobs if not _valid_chunk(root, start, count)]
    if pending:
        parts = min(workers, len(pending))
        groups = [pending[len(pending) * i // parts:len(pending) * (i + 1) // parts] for i in range(parts)]
        args = [(str(source), str(model), str(root), group, threads, every) for group in groups]
        done = frame_count - sum(count for _, count in pending)  # chunks kept from a stopped run
        report("detect", done, frame_count)
        if parts == 1:
            global _tick
            count = itertools.count(done + 1)
            _tick = lambda: report("detect", next(count), frame_count)
            try:
                _detect_group(*args[0])
            finally:
                _tick = None
        else:
            context = mp.get_context("spawn")
            counter = context.Value("L", 0)
            with context.Pool(processes=parts, initializer=_count_into, initargs=(counter,)) as pool:
                result = pool.starmap_async(_detect_group, args)
                while not result.ready():
                    result.wait(1)
                    report("detect", done + counter.value, frame_count)
                result.get()
    loaded = load_detection_chunks(root, frame_count)
    if loaded is None:
        raise RuntimeError("detection chunks failed validation")
    return loaded
