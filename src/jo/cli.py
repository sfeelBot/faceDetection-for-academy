"""Command line interface for batch face mosaicing."""
from __future__ import annotations

import argparse
import os
import sys
import tomllib
from pathlib import Path

from .applog import log, start as start_log
from .mosaic import STYLES
from .runner import Settings, batch

_KEYS = {"model", "blocks", "codec", "workers", "x264_threads", "detect_every", "review_score", "review_ignore_edge", "style"}


def load_settings(path: Path | None = None) -> Settings:
    path = Path(path) if path else None
    values = {}
    if path is not None:
        try:
            values = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"could not read config: {path}") from exc
        unknown = set(values) - _KEYS
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if getattr(sys, "frozen", False):  # the exe folder; the model sits in models/ beside it
        root, fallback = Path(sys.executable).parent, "models/scrfd_500m.onnx"
    else:
        root, fallback = Path(__file__).resolve().parents[2], "work/models/scrfd_500m.onnx"
    model = Path(values.get("model", fallback))
    if not model.is_absolute():
        model = (path.parent if "model" in values else root) / model  # the default is not config-relative
    blocks = values.get("blocks", 8)
    codec = values.get("codec", "libx264")
    workers = values.get("workers", 0)  # 0: choose from the processor count
    threads = values.get("x264_threads", 0)
    style = values.get("style", "mosaic")
    every = values.get("detect_every", 1)
    score = values.get("review_score", .5)
    ignore_edge = values.get("review_ignore_edge", True)
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError("review_score must be a number from 0 to 1")
    if not isinstance(ignore_edge, bool):
        raise ValueError("review_ignore_edge must be true or false")
    if isinstance(every, bool) or not isinstance(every, int) or not 1 <= every <= 4:
        raise ValueError("detect_every must be an integer from 1 to 4")
    if isinstance(blocks, bool) or not isinstance(blocks, int) or not 2 <= blocks <= 8:
        raise ValueError("blocks must be an integer from 2 to 8")
    if codec not in {"libx264", "h264_nvenc"}:
        raise ValueError("codec must be libx264 or h264_nvenc")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (workers, threads)):
        raise ValueError("workers and x264_threads must be 0 (automatic) or positive integers")
    if style not in STYLES:
        raise ValueError("style must be mosaic or blur")
    cpu = os.cpu_count() or 1
    workers = workers or max(1, min(4, cpu // 4))
    threads = threads or max(1, min(4, cpu // 3))
    return Settings(model=model.resolve(), blocks=blocks, codec=codec, workers=workers, x264_threads=threads, detect_every=every,
                    review_score=score, review_ignore_edge=ignore_edge, style=style)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jo")
    commands = parser.add_subparsers(dest="command", required=True)
    blur = commands.add_parser("blur")
    blur.add_argument("input", type=Path)
    blur.add_argument("output", type=Path)
    blur.add_argument("--config", type=Path, default=None)
    blur.add_argument("--redetect", action="store_true")
    args = parser.parse_args(argv)
    import onnxruntime

    if hasattr(onnxruntime, "disable_telemetry_events"):
        onnxruntime.disable_telemetry_events()
    onnxruntime.set_default_logger_severity(3)  # the model warns about output shapes on every crop
    start_log("run")
    try:
        log.info("blur %s -> %s", args.input, args.output)
        settings = load_settings(args.config)
        code = batch(args.input, args.output, settings=settings, redetect=args.redetect)
        log.info("finished, exit code %d", code)
        return code
    except (OSError, ValueError, FileNotFoundError) as exc:
        log.exception("stopped")
        parser.error(str(exc))
    except BaseException:
        log.exception("stopped")
        raise
    return 2
