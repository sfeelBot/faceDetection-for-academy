"""PTS-aware frame probing and extraction."""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .ffmpeg import NO_WINDOW, resolve_tool


@dataclass(frozen=True)
class FrameInfo:
    index: int
    pts: float
    pict_type: str


def probe_frames(video: str | Path, *, timeout: float | None = None) -> list[FrameInfo]:
    path = Path(video)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"input video is missing or empty: {path}")
    command = [resolve_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "frame=best_effort_timestamp_time,pict_type", "-of", "json", str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"ffprobe timed out: {path}") from exc
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")
    try:
        raw = json.loads(result.stdout).get("frames", [])
        return [FrameInfo(i, float(frame["best_effort_timestamp_time"]), frame.get("pict_type", ""))
                for i, frame in enumerate(raw)]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("ffprobe returned invalid frame metadata") from exc


def extract_frame(video: str | Path, k: int, output: str | Path, *, frames: Sequence[FrameInfo] | None = None) -> Path:
    metadata = list(frames) if frames is not None else probe_frames(video)
    if k < 0 or k >= len(metadata):
        raise IndexError(f"frame index out of range: {k}")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [resolve_tool("ffmpeg"), "-y", "-i", str(video), "-vf", f"select=eq(n\\,{k})", "-fps_mode", "passthrough", "-frames:v", "1", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=NO_WINDOW)
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg frame extraction failed for K={k}: {result.stderr.strip()}")
    return destination


def write_index(video: str | Path, frames: Sequence[FrameInfo], output: str | Path) -> Path:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video": str(video), "frames": [asdict(frame) for frame in frames]}
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def assert_unique_images(paths: Sequence[str | Path]) -> None:
    hashes: set[str] = set()
    for path in paths:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest in hashes:
            raise RuntimeError(f"duplicate extracted PNG: {path}")
        hashes.add(digest)

