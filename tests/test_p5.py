import hashlib
import json
from pathlib import Path

from jo.detect import Box, _write_detection_chunk, load_detection_chunks
from jo.pipeline import _encoder_command
from jo.recheck import TrackedBox
from jo.runner import Settings, job_name, run_one


def test_detection_chunk_writes_empty_frames_and_done_hash(tmp_path):
    rows = {0: [Box(1, 2, 10, 11, 0.5)], 1: []}
    _write_detection_chunk(tmp_path, 0, 2, rows)

    payload = (tmp_path / "det_00000000.jsonl").read_bytes()
    marker = json.loads((tmp_path / "det_00000000.done").read_text(encoding="utf-8"))
    assert json.loads(payload.splitlines()[1]) == {"frame": 1, "boxes": []}
    assert marker == {"start": 0, "count": 2, "sha256": hashlib.sha256(payload).hexdigest()}
    assert load_detection_chunks(tmp_path, 2) == rows


def test_invalid_detection_chunk_is_not_loaded(tmp_path):
    _write_detection_chunk(tmp_path, 0, 1, {0: []})
    (tmp_path / "det_00000000.done").write_text("{}", encoding="utf-8")
    assert load_detection_chunks(tmp_path, 1) is None


def test_x264_threads_is_explicit_and_default_is_four():
    command = _encoder_command("libx264", 2, 4, 5, 4)
    assert command[command.index("-threads") + 1] == "4"
    assert "0" not in command


def test_job_name_is_short_hash_and_clean_does_not_require_input(tmp_path):
    source = tmp_path / "video.mp4"
    name = job_name(source)
    assert len(name) <= 16
    assert name != source.stem


def test_manifest_mismatch_discards_old_job(tmp_path):
    job = tmp_path / "job"
    from jo.runner import prepare_job
    prepare_job(job, {"version": 1})
    (job / "stale.part").write_text("stale")
    prepare_job(job, {"version": 2})
    assert not (job / "stale.part").exists()
    assert json.loads((job / "manifest.json").read_text()) == {"version": 2}


def test_run_one_success_removes_job_and_writes_status(tmp_path, monkeypatch):
    source = tmp_path / "success.mp4"
    source.write_bytes(b"video")
    model = tmp_path / "model.onnx"; model.write_bytes(b"model")
    monkeypatch.setattr("jo.runner.detect_video", lambda *args, **kwargs: {0: []})
    monkeypatch.setattr("jo.runner.build_faces", lambda *args, **kwargs: ({0: [TrackedBox(Box(1, 1, 8, 8, .9), "detected", .9, 1)]}, []))
    monkeypatch.setattr("jo.runner._probe", lambda *args, **kwargs: ({"width": 16, "height": 16}, {}))
    monkeypatch.setattr("jo.runner.run_pipeline", lambda _i, output, **kwargs: output.write_bytes(b"out"))
    (tmp_path / "out").mkdir()
    from jo.runner import _status
    _status(tmp_path / "out", "other.mp4", status="review_required", releasable=False)
    monkeypatch.setattr("jo.runner.write_report", lambda *args, **kwargs: None)
    assert run_one(source, out_dir=tmp_path / "out", work_dir=tmp_path / "work", settings=Settings(model=model)) == 0
    assert not (tmp_path / "work" / job_name(source)).exists()
    status = json.loads((tmp_path / "out/STATUS.json").read_text(encoding="utf-8"))
    assert status["releasable"] is False
    assert set(status["videos"]) == {"other.mp4", "success.mp4"}


def test_run_one_failure_keeps_job_and_removes_parts(tmp_path, monkeypatch):
    source = tmp_path / "failure.mp4"
    source.write_bytes(b"video")
    model = tmp_path / "model.onnx"; model.write_bytes(b"model")
    monkeypatch.setattr("jo.runner.detect_video", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    (tmp_path / "out").mkdir()
    part = tmp_path / "out/failure.mp4.part.mp4"
    part.write_bytes(b"part")
    assert run_one(source, out_dir=tmp_path / "out", work_dir=tmp_path / "work", settings=Settings(model=model)) == 1
    assert (tmp_path / "work" / job_name(source)).exists()
    assert not part.exists()


def test_detect_video_keeps_frame_numbers_across_chunks_and_resume(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from jo import detect

    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    for index in range(11):
        writer.write(np.full((32, 32, 3), index * 20, np.uint8))
    writer.release()

    class Brightness:
        def detect(self, image):
            return [Box(0, 0, 4, 4, round(float(image.mean()) / 20) / 100)]

    monkeypatch.setattr(detect, "CHUNK_FRAMES", 4)
    monkeypatch.setattr(detect, "probe_frames", lambda path: range(11))
    monkeypatch.setattr(detect, "create_detector", lambda *args, **kwargs: Brightness())
    job = tmp_path / "job"
    first = detect.detect_video(video, job, model="m")
    assert [first[f][0].score for f in range(11)] == [f / 100 for f in range(11)]
    (job / "det_00000000.done").unlink()
    (job / "det_00000008.done").unlink()
    assert detect.detect_video(video, job, model="m") == first
