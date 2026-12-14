"""Deterministic, checkpointed pass-through video pipeline for P2."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from .ffmpeg import NO_WINDOW, is_vfr, resolve_tool
from .frames import FrameInfo, probe_frames


FrameHook = Callable[[int, np.ndarray], np.ndarray]


class PipelineError(RuntimeError):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PipelineResult:
    input: Path
    output: Path
    frame_count: int
    fps: Fraction
    elapsed_seconds: float
    stages: dict[str, float] = field(default_factory=dict)


def _run_checked(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"command timed out: {' '.join(command[:3])}") from exc
    if result.returncode != 0:
        raise PipelineError(f"ffmpeg command failed ({result.returncode}): {result.stderr[-4000:]}")
    return result


def _probe(input_path: Path, *, timeout: float = 30) -> tuple[dict, dict]:
    command = [resolve_tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(input_path)]
    result = _run_checked(command, timeout=timeout)
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        video = next(stream for stream in streams if stream.get("codec_type") == "video")
    except (KeyError, StopIteration, TypeError, json.JSONDecodeError) as exc:
        raise PipelineError("ffprobe did not find a video stream") from exc
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), {})
    return video, audio


def _fps(stream: dict) -> Fraction:
    for key in ("r_frame_rate", "avg_frame_rate"):
        value = str(stream.get(key, "0/0"))
        try:
            rate = Fraction(value)
        except (ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return rate
    raise PipelineError("video has no usable frame rate", 2)


def _drain(pipe, sink: list[str]) -> None:
    try:
        while True:
            chunk = pipe.read(65536)
            if not chunk:
                break
            sink.append(chunk.decode("utf-8", errors="replace"))
    finally:
        pipe.close()


def _stop(proc: subprocess.Popen, *, timeout: float) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


def _finish(proc: subprocess.Popen, stderr: list[str], *, timeout: float, label: str) -> None:
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _stop(proc, timeout=2)
        raise PipelineError(f"{label} timed out") from exc
    if code != 0:
        raise PipelineError(f"{label} failed ({code}): {''.join(stderr)[-4000:]}")


def _encoder_command(encoder: str, width: int, height: int, fps: int | Fraction, x264_threads: int = 4, *, count: int | None = None) -> list[str]:
    """Return the stable raw-video encoder arguments used for each segment."""
    command = [resolve_tool("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s:v", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
               "-an", "-c:v", encoder]
    if count is not None:
        command += ["-frames:v", str(count)]
    if encoder == "libx264":
        command += ["-crf", "14", "-preset", "medium", "-threads", str(x264_threads)]
    elif encoder == "h264_nvenc":
        command += ["-cq", "14", "-preset", "medium"]
    return command


def _encode_segment(
    decoder: subprocess.Popen,
    start: int,
    count: int,
    width: int,
    height: int,
    fps: Fraction,
    destination: Path,
    encoder: str,
    hook: FrameHook,
    timeout: float,
    x264_threads: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = _encoder_command(encoder, width, height, fps, x264_threads, count=count)
    command += ["-pix_fmt", "yuv420p", "-video_track_timescale", "60000", str(destination)]
    stderr: list[str] = []
    encoder_proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    creationflags=NO_WINDOW)
    stderr_thread = threading.Thread(target=_drain, args=(encoder_proc.stderr, stderr), daemon=True)
    stderr_thread.start()
    frame_size = width * height * 3
    try:
        for index in range(start, start + count):
            raw = decoder.stdout.read(frame_size)
            if len(raw) != frame_size:
                raise PipelineError(f"decoder ended before frame {index}")
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            processed = hook(index, frame)
            if not isinstance(processed, np.ndarray) or processed.shape != frame.shape or processed.dtype != np.uint8:
                raise PipelineError("process_frame must return a uint8 BGR frame with the input shape")
            encoder_proc.stdin.write(np.ascontiguousarray(processed).tobytes())
        encoder_proc.stdin.close()
        encoder_proc.stdin = None
        _finish(encoder_proc, stderr, timeout=timeout, label="encoder")
    except (BrokenPipeError, OSError) as exc:
        _stop(encoder_proc, timeout=2)
        raise PipelineError(f"encoder pipe failed: {exc}") from exc
    except BaseException:
        _stop(encoder_proc, timeout=2)
        raise
    finally:
        stderr_thread.join(timeout=2)


def _discard_frames(decoder: subprocess.Popen, count: int, frame_size: int) -> None:
    remaining = count * frame_size
    while remaining:
        chunk = decoder.stdout.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise PipelineError("decoder ended while reusing a checkpoint")
        remaining -= len(chunk)


def _segment_valid(path: Path, marker: Path, expected: int, width: int, height: int, *, timeout: float = 30) -> bool:
    if not path.is_file() or path.stat().st_size == 0 or not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if data != {"frames": expected, "width": width, "height": height}:
            return False
        frames = probe_frames(path, timeout=timeout)
        if len(frames) != expected:
            return False
        check = subprocess.run([resolve_tool("ffmpeg"), "-v", "error", "-i", str(path), "-f", "null", "-"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                               creationflags=NO_WINDOW)
        return check.returncode == 0
    except TimeoutError as exc:
        raise PipelineError("ffprobe timed out while validating segment") from exc
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        return False


def _concat(segments: list[Path], destination: Path, timeout: float) -> None:
    list_path = destination.with_suffix(".concat.txt")
    content = "\n".join("file '" + str(path.resolve()).replace("'", "'\\''") + "'" for path in segments) + "\n"
    list_path.write_text(content, encoding="utf-8")
    try:
        _run_checked([resolve_tool("ffmpeg"), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                      str(list_path), "-c", "copy", "-movflags", "+faststart", str(destination)], timeout=timeout)
    finally:
        list_path.unlink(missing_ok=True)


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    segment_frames: int = 3600,
    process_frame: FrameHook | None = None,
    encoder: str = "libx264",
    x264_threads: int = 4,
    work_dir: str | Path | None = None,
    timeout: float = 30,
    count: int | None = None,
) -> PipelineResult:
    """Run P2 pass-through processing and atomically publish the verified output."""
    started = time.perf_counter()
    source = Path(input_path)
    output = Path(output_path)
    if not source.is_file() or source.stat().st_size == 0:
        raise PipelineError(f"input is missing or empty: {source}")
    if segment_frames < 1:
        raise PipelineError("segment_frames must be positive")
    if encoder not in {"libx264", "h264_nvenc"}:
        raise PipelineError(f"unsupported encoder: {encoder}")
    if x264_threads < 1:
        raise PipelineError("x264_threads must be positive")
    try:
        video, audio = _probe(source, timeout=timeout)
        source_frames = probe_frames(source, timeout=timeout)
    except TimeoutError as exc:
        raise PipelineError("ffprobe timed out") from exc
    if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
        raise PipelineError("P2 accepts only 8-bit yuv420p H.264 input", 3)
    fps = _fps(video)
    if is_vfr(video, [frame.pts for frame in source_frames]):
        raise PipelineError("P2 accepts CFR input only", 2)
    if not source_frames:
        raise PipelineError("input has no video frames")
    width, height = int(video["width"]), int(video["height"])
    if count is not None and count != len(source_frames):
        raise PipelineError(f"frame count argument {count} does not match input {len(source_frames)}")
    hook = process_frame or (lambda _index, frame: frame)
    root = Path(work_dir) if work_dir else Path("work") / "p2" / source.stem
    root.mkdir(parents=True, exist_ok=True)
    segments: list[Path] = []
    decoder: subprocess.Popen | None = None
    decoder_stderr: list[str] = []
    stages: dict[str, float] = {}
    stage_started = time.perf_counter()
    try:
        decoder_command = [resolve_tool("ffmpeg"), "-loglevel", "error", "-i", str(source), "-map", "0:v:0",
                           "-f", "rawvideo", "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "pipe:1"]
        decoder = subprocess.Popen(decoder_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=NO_WINDOW)
        threading.Thread(target=_drain, args=(decoder.stderr, decoder_stderr), daemon=True).start()
        for start in range(0, len(source_frames), segment_frames):
            count = min(segment_frames, len(source_frames) - start)
            segment = root / f"seg_{start:08d}.mp4"
            marker = root / f"seg_{start:08d}.done"
            if not _segment_valid(segment, marker, count, width, height, timeout=timeout):
                segment.unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
                _encode_segment(decoder, start, count, width, height, fps, segment, encoder, hook, timeout, x264_threads)
                if not _segment_valid(segment, marker, count, width, height, timeout=timeout):
                    marker.write_text(json.dumps({"frames": count, "width": width, "height": height}), encoding="utf-8")
                    if not _segment_valid(segment, marker, count, width, height, timeout=timeout):
                        raise PipelineError(f"segment verification failed: {segment}")
            else:
                _discard_frames(decoder, count, width * height * 3)
            segments.append(segment)
        if decoder.stdout:
            decoder.stdout.close()
        _finish(decoder, decoder_stderr, timeout=timeout, label="decoder")
        stages["decode_encode"] = time.perf_counter() - stage_started
    except BaseException:
        if decoder is not None:
            _stop(decoder, timeout=2)
        raise
    finally:
        if decoder is not None and decoder.stdout:
            decoder.stdout.close()
    stage_started = time.perf_counter()
    video_only = root / "video.tmp.mp4"
    _concat(segments, video_only, timeout)
    stages["concat"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    video_duration = len(source_frames) / float(fps)
    part = output.with_name(output.name + ".part.mp4")
    part.unlink(missing_ok=True)
    command = [resolve_tool("ffmpeg"), "-y", "-loglevel", "error", "-i", str(video_only)]
    if audio:
        video_start = float(video.get("start_time") or 0)
        audio_start = float(audio.get("start_time") or 0)
        offset = audio_start - video_start
        command += ["-itsoffset", f"{offset:.6f}", "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?"]
    else:
        command += ["-map", "0:v:0"]
    command += ["-c", "copy", "-t", f"{video_duration:.9f}", "-movflags", "+faststart", str(part)]
    _run_checked(command, timeout=timeout)
    stages["audio_mux"] = time.perf_counter() - stage_started
    try:
        result_frames = probe_frames(part, timeout=timeout)
    except TimeoutError as exc:
        part.unlink(missing_ok=True)
        raise PipelineError("ffprobe timed out") from exc
    expected_pts = [frame.pts - source_frames[0].pts for frame in source_frames]
    actual_pts = [frame.pts for frame in result_frames]
    if len(actual_pts) != len(expected_pts) or any(abs(a - b) > 0.001 for a, b in zip(actual_pts, expected_pts)):
        part.unlink(missing_ok=True)
        raise PipelineError("output PTS differs from normalized input by more than 1ms")
    verify = subprocess.run([resolve_tool("ffmpeg"), "-v", "error", "-i", str(part), "-f", "null", "-"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           creationflags=NO_WINDOW)
    if verify.returncode != 0 or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        raise PipelineError(f"final output verification failed: {verify.stderr[-4000:]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, output)
    stages["final_verify_replace"] = time.perf_counter() - stage_started
    video_only.unlink(missing_ok=True)
    for segment in segments:
        segment.unlink(missing_ok=True)
        segment.with_suffix(".done").unlink(missing_ok=True)
    try:
        root.rmdir()
    except OSError:
        pass
    return PipelineResult(source, output, len(result_frames), fps, time.perf_counter() - started, stages)
