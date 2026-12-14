"""Reusable single-video and folder runners for the jo command line interface."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .applog import log as applog
from .detect import detect_video
from .faces import build_faces, faces_json
from .ffmpeg import resolve_tool
from .mosaic import apply_mosaic, build_frame_boxes, smooth_boxes
from .pipeline import _probe, run_pipeline
from .progress import report
from .report import apply_corrections, corrections_sha, load_manual, suspect_spans, write_report


@dataclass(frozen=True)
class Settings:
    model: Path
    blocks: int = 8
    codec: str = "libx264"
    workers: int = 3
    x264_threads: int = 4
    detect_every: int = 1
    review_score: float = .5
    review_ignore_edge: bool = True
    style: str = "mosaic"


def render_spec(settings: Settings) -> dict:
    """What decides the output's pixels. The default style is left out so older outputs stay reusable."""
    spec = {"blocks": settings.blocks, "codec": settings.codec}
    if settings.style != "mosaic":
        spec["style"] = settings.style
    return spec


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def job_name(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def _manifest(source: Path, settings: Settings) -> dict:
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "src" / "jo").glob("*.py"))
    if getattr(sys, "frozen", False):  # no source files: the exe carries the code
        root, files = Path(sys.executable).parent, [Path(sys.executable)]
    return {
        "input": {"path": str(source.resolve()), "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns, "sha256": sha256(source)},
        "model": {"path": str(settings.model.resolve()), "sha256": sha256(settings.model) if settings.model.is_file() else None},
        "source": {str(path.relative_to(root)): sha256(path) for path in files},
        "parameters": {"workers": settings.workers, "x264_threads": settings.x264_threads,
                       **render_spec(settings), "chunk_frames": 1800,
                       "long_side": 1280, "confidence": .05, "detect_every": settings.detect_every},
    }


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _manual(path: Path, input_sha: str, faces_sha: str) -> dict:
    if path.is_file():
        return load_manual(path)
    return {"input_sha256": input_sha, "faces_sha256": faces_sha, "add": [], "remove": [], "approved": False}


def prepare_job(job_dir: Path, manifest: dict) -> None:
    marker = job_dir / "manifest.json"
    if marker.is_file() and _load_json(marker) != manifest:
        shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(marker, manifest)


def _status(root: Path, name: str, **fields) -> None:
    payload = _load_json(root / "STATUS.json")
    videos = payload.get("videos", {}) if isinstance(payload.get("videos", {}), dict) else {}
    videos[name] = fields
    releasable = bool(videos) and all(row.get("releasable") is True for row in videos.values())
    _write_json_atomic(root / "STATUS.json", {"releasable": releasable, "videos": videos})


def _manual_counts(manual: dict) -> tuple[int, int]:
    return (sum(x["to"] - x["from"] + 1 for x in manual.get("add", [])),
            sum(x["to"] - x["from"] + 1 for x in manual.get("remove", [])))


def _detection(model_sha: str | None, settings: Settings) -> dict:
    """What decides which faces are found; a change invalidates saved faces."""
    value = {"model_sha256": model_sha, "long_side": 1280, "confidence": .05}
    if settings.detect_every != 1:
        value["detect_every"] = settings.detect_every
    return value


def output_is_reusable(source: Path, output: Path, faces: Path, meta_path: Path, settings: Settings, redetect: bool) -> bool:
    if redetect or not (output.is_file() and faces.is_file() and meta_path.is_file()):
        return False
    meta = _load_json(meta_path)
    if meta.get("render") != render_spec(settings):
        return False
    if meta.get("input_sha256") != sha256(source) or meta.get("faces_sha256") != sha256(faces):
        return False
    if meta.get("output_sha256") != sha256(output):
        return False
    detection = meta.get("detection", {})
    expected = _detection(sha256(settings.model) if settings.model.is_file() else None, settings)
    return detection == expected and isinstance(meta.get("rendered_corrections_sha256"), str)


def run_one(input_path: Path, *, out_dir: Path, work_dir: Path, settings: Settings, redetect: bool = False) -> int:
    source = Path(input_path).resolve()
    out_dir = Path(out_dir).resolve(); work_dir = Path(work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    output, faces_path = out_dir / f"{stem}.mp4", out_dir / f"{stem}.faces.json"
    meta_path, manual_path = out_dir / f"{stem}.meta.json", out_dir / f"{stem}.manual.json"
    log_path = out_dir / f"{stem}.log"
    job = work_dir / job_name(source)
    log: list[dict] = []
    started = time.perf_counter()
    try:
        manifest = _manifest(source, settings)
        prepare_job(job, manifest)
        video, _audio = _probe(source)
        width, height = int(video["width"]), int(video["height"])
        applog.info("video %s: %dx%d, fps %s, codec %s, %s s, %d bytes; %s", source.name, width, height,
                    video.get("avg_frame_rate"), video.get("codec_name"), video.get("duration"),
                    source.stat().st_size, settings)
        input_sha = manifest["input"]["sha256"]
        if manual_path.is_file():
            load_manual(manual_path)
        detection = _detection(manifest["model"]["sha256"], settings)
        old = _load_json(meta_path)
        faces_reusable = (not redetect and faces_path.is_file() and old.get("input_sha256") == input_sha
                          and old.get("detection") == detection and old.get("faces_sha256") == sha256(faces_path))
        if faces_reusable:
            payload = _load_json(faces_path); rejected = old.get("rejected", []); frame_count = int(old["frames"])
            scene_breaks = old.get("scene_breaks", []); log.append({"stage": "detect", "status": "skipped"})
        else:
            detections = detect_video(source, job, model=settings.model, workers=settings.workers, every=settings.detect_every)
            frame_count = len(detections)
            faces, rejected = build_faces(source, detections, job, model=settings.model)
            payload = faces_json(faces)
            gray_meta = job / "gray.gray.json"
            scene_breaks = _load_json(gray_meta).get("scene_breaks", [])
            _write_json_atomic(faces_path, payload)
        faces_sha = sha256(faces_path)
        manual = _manual(manual_path, input_sha, faces_sha)
        manual_sha = corrections_sha(manual)
        approved = manual.get("approved") is True
        can_reuse = output_is_reusable(source, output, faces_path, meta_path, settings, redetect)
        render_matches = can_reuse and old.get("rendered_corrections_sha256") == manual_sha
        # The report and status describe the corrected boxes, whether or not a render is needed.
        corrected = apply_corrections(payload, manual, frame_count, width, height)
        if render_matches:
            log.append({"stage": "render", "status": "skipped"})
        else:
            boxes = smooth_boxes(corrected); by_frame = {f: tuple(v) for f, v in boxes.items()}
            # Finished segments are only good for these very boxes drawn this very way.
            render_key = hashlib.sha256(json.dumps([faces_sha, manual_sha, render_spec(settings)],
                                                   sort_keys=True).encode()).hexdigest()[:16]
            for stale in job.glob("render-*"):  # left by a stopped run of other boxes; never reusable
                if stale.name != f"render-{render_key}":
                    shutil.rmtree(stale, ignore_errors=True)
            def process(index, frame):
                image = apply_mosaic(frame, by_frame.get(index, ()), max_grid=settings.blocks, style=settings.style)
                report("render", index + 1, frame_count)
                return image
            # Close the release gate before the output can change, so a killed run cannot leave it open.
            _status(out_dir, source.name, status="rendering", releasable=False, reasons=[])
            if approved:  # an approval belongs to the output that existed when it was given
                _write_json_atomic(manual_path, {**manual, "approved": False})
            run_pipeline(source, output, process_frame=process, count=frame_count, encoder=settings.codec,
                         x264_threads=settings.x264_threads, work_dir=job / f"render-{render_key}", timeout=600)
            log.append({"stage": "render", "status": "ok"})
        current_meta = {"detection": detection, "input_sha256": input_sha, "faces_sha256": faces_sha,
                        "output_sha256": sha256(output), "frames": frame_count, "width": width, "height": height,
                        "fps": float(Fraction(str(video.get("avg_frame_rate", "1/1")))), "rejected": rejected,
                        "rendered_corrections_sha256": manual_sha, "scene_breaks": scene_breaks,
                        "render": render_spec(settings)}
        _write_json_atomic(meta_path, current_meta)
        fps = current_meta["fps"]
        spans = suspect_spans(corrected, frame_count, fps, scene_breaks, width=width, height=height,
                              score=settings.review_score, ignore_edge=settings.review_ignore_edge)
        write_report(out_dir / f"{stem}.report.html", output, spans,
                     {"frames": frame_count, "boxes": sum(map(len, corrected.values())), "input_sha256": input_sha, "faces_sha256": faces_sha}, corrected)
        reasons = []
        if approved and manual.get("input_sha256") != input_sha: reasons.append("input_sha256_mismatch")
        if approved and manual.get("faces_sha256") != faces_sha: reasons.append("faces_sha256_mismatch")
        rendered_ok = can_reuse and old.get("rendered_corrections_sha256") == manual_sha
        if approved and not rendered_ok:
            reasons.append("corrections_not_rendered")
        releasable = approved and not reasons
        if not any(payload.values()):
            reasons.append("no_detections")  # a note for the person, not a block
        added, removed = _manual_counts(manual)
        _status(out_dir, source.name, status="reviewed" if releasable else ("review_required" if spans else "no_suspects"),
                releasable=releasable, frames=frame_count, rejected=len(rejected), spans=len(spans),
                removed_by_manual=removed, added_by_manual=added, reasons=reasons)
        log.append({"stage": "complete", "status": "ok", "seconds": round(time.perf_counter() - started, 3)})
        _write_json_atomic(log_path, {"events": log})
        shutil.rmtree(job, ignore_errors=True)
        applog.info("done %s in %.0f s: %d frames, %d spans", source.name, time.perf_counter() - started,
                    frame_count, len(spans))
        return 0
    except Exception as exc:  # KeyboardInterrupt stops the whole batch
        applog.exception("failed %s after %.0f s", source.name, time.perf_counter() - started)
        for part in out_dir.glob("*.part.mp4"): part.unlink(missing_ok=True)
        _status(out_dir, source.name, status="failed", releasable=False, reasons=[str(exc)])
        log.append({"stage": "failed", "status": "failed", "error": str(exc)})
        _write_json_atomic(log_path, {"events": log})
        return 1
    finally:
        # The one full-resolution picture in a kept job: people the detector missed stay in it.
        # A resumed run computes the same background again.
        (job / "background.npy").unlink(missing_ok=True)


def _validate_paths(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Refuse an output that could touch the sources: same folder, inside it, or around it."""
    source = input_dir.resolve(); target = output_dir.resolve()
    a, b = Path(os.path.normcase(source)), Path(os.path.normcase(target))
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("output directory must be outside input directory")
    return source, target


def batch(input_dir: Path, output_dir: Path, *, settings: Settings, redetect: bool = False) -> int:
    source, target = _validate_paths(input_dir, output_dir)
    videos = sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"), key=lambda p: p.name.lower())
    if not videos:
        raise ValueError("input directory contains no mp4 files")
    resolve_tool("ffmpeg"); resolve_tool("ffprobe")
    if not settings.model.is_file():
        raise FileNotFoundError(f"model does not exist: {settings.model}")
    failures: list[str] = []; skipped = 0; completed = 0
    for number, video in enumerate(videos, 1):
        print(f"[{number}/{len(videos)}] {video.name}", flush=True)
        output = target / f"{video.stem}.mp4"
        if output.exists():
            try:
                if output.samefile(video): raise ValueError("output file aliases an input file")
            except FileNotFoundError: pass
        meta_path = target / f"{video.stem}.meta.json"
        faces_path = target / f"{video.stem}.faces.json"
        old = _load_json(meta_path)
        manual_path = target / f"{video.stem}.manual.json"
        manual = _load_json(manual_path) if manual_path.is_file() else {"add": [], "remove": []}
        was_skippable = (output_is_reusable(video, output, faces_path, meta_path, settings, redetect)
                         and old.get("rendered_corrections_sha256") == corrections_sha(manual))
        result = run_one(video, out_dir=target, work_dir=target / ".jo-work", settings=settings, redetect=redetect)
        if result == 0:
            if was_skippable:
                skipped += 1
            else:
                completed += 1
        else:
            row = _load_json(target / "STATUS.json").get("videos", {}).get(video.name, {})
            failures.append(f"{video.name}: {'; '.join(row.get('reasons', []))}")
    print(f"완료 {completed}, 건너뜀 {skipped}, 실패 {len(failures)}")
    for line in failures:
        print(f"  실패 {line}")
    if failures:
        print("실패한 영상의 출력은 쓰지 말 것: 가려지지 않은 내용이 있을 수 있음")
    return 1 if failures else 0
