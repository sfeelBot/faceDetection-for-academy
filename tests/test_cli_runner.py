import json
from pathlib import Path

import pytest

from jo.cli import load_settings
from jo.runner import Settings, batch, output_is_reusable, run_one


def test_settings_defaults_and_validation(tmp_path):
    config = tmp_path / "jo.toml"
    config.write_text("", encoding="utf-8")
    settings = load_settings(config)
    assert settings.blocks == 8
    assert settings.codec == "libx264"
    assert settings.workers == 3
    assert settings.x264_threads == 4
    with pytest.raises(ValueError, match="unknown"):
        (tmp_path / "bad.toml").write_text("wat = 1", encoding="utf-8")
        load_settings(tmp_path / "bad.toml")


def test_settings_rejects_invalid_blocks(tmp_path):
    path = tmp_path / "jo.toml"
    path.write_text("blocks = 9", encoding="utf-8")
    with pytest.raises(ValueError, match="blocks"):
        load_settings(path)


def test_output_path_protection_includes_parent_and_aliases(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    with pytest.raises(ValueError):
        batch(source, source / "out", settings=Settings(model=tmp_path / "model"))
    with pytest.raises(ValueError):
        batch(source, tmp_path, settings=Settings(model=tmp_path / "model"))


def test_run_one_passes_settings_and_writes_atomic_meta(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"input")
    out = tmp_path / "out"
    work = out / ".jo-work"
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")
    settings = Settings(model=model, blocks=4, codec="h264_nvenc", workers=2, x264_threads=3)
    calls = {}
    monkeypatch.setattr("jo.runner._probe", lambda *a, **k: ({"width": 16, "height": 16, "avg_frame_rate": "1/1"}, {}))
    def detect(*args, **kwargs):
        calls["detect"] = kwargs
        return {0: []}
    monkeypatch.setattr("jo.runner.detect_video", detect)
    monkeypatch.setattr("jo.runner.build_faces", lambda *a, **k: ({0: []}, []))
    def render(*args, **kwargs):
        calls["render"] = kwargs
        args[1].write_bytes(b"output")
    monkeypatch.setattr("jo.runner.run_pipeline", render)
    monkeypatch.setattr("jo.runner.write_report", lambda *a, **k: None)
    assert run_one(source, out_dir=out, work_dir=work, settings=settings, redetect=False) == 0
    meta = json.loads((out / "clip.meta.json").read_text(encoding="utf-8"))
    assert meta["render"] == {"blocks": 4, "codec": "h264_nvenc"}
    assert calls["detect"]["model"] == model
    assert calls["detect"]["workers"] == 2
    assert calls["render"]["encoder"] == "h264_nvenc"
    assert calls["render"]["x264_threads"] == 3
    assert output_is_reusable(source, out / "clip.mp4", out / "clip.faces.json", out / "clip.meta.json", settings, False)


def test_batch_continues_after_one_failure_and_interrupt_is_not_swallowed(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in"
    source.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (source / name).write_bytes(b"x")
    out = tmp_path / "out"
    model = tmp_path / "model"
    model.write_bytes(b"model")
    seen = []
    def fake(path, **kwargs):
        seen.append(path.name)
        return 1 if path.name == "a.mp4" else 0
    monkeypatch.setattr("jo.runner.run_one", fake)
    assert batch(source, out, settings=Settings(model=model)) == 1
    assert seen == ["a.mp4", "b.mp4"]

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr("jo.runner.run_one", interrupt)
    with pytest.raises(KeyboardInterrupt):
        batch(source, out, settings=Settings(model=model))


def test_paths_on_different_roots_are_allowed_and_nesting_is_not(tmp_path):
    import pytest

    from jo.runner import _validate_paths

    other = "D:/elsewhere/out" if str(tmp_path)[0].upper() != "D" else "C:/elsewhere/out"
    _validate_paths(tmp_path, Path(other))
    for bad in (tmp_path, tmp_path / "out", tmp_path.parent, tmp_path / "x" / ".." / "out"):
        with pytest.raises(ValueError):
            _validate_paths(tmp_path, bad)


def test_reuse_rules_skip_rerender_and_redo(tmp_path, monkeypatch):
    """Count detect and render calls across reruns of one video."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"input")
    out, model = tmp_path / "out", tmp_path / "model.onnx"
    model.write_bytes(b"model")
    calls = {"detect": 0, "render": 0}

    def detect(*args, **kwargs):
        calls["detect"] += 1
        return {0: []}

    def render(*args, **kwargs):
        calls["render"] += 1
        args[1].write_bytes(b"output")

    monkeypatch.setattr("jo.runner._probe", lambda *a, **k: ({"width": 16, "height": 16, "avg_frame_rate": "1/1"}, {}))
    monkeypatch.setattr("jo.runner.detect_video", detect)
    monkeypatch.setattr("jo.runner.build_faces", lambda *a, **k: ({0: []}, []))
    monkeypatch.setattr("jo.runner.run_pipeline", render)
    monkeypatch.setattr("jo.runner.write_report", lambda *a, **k: None)

    def run(**settings):
        before = dict(calls)
        assert run_one(source, out_dir=out, work_dir=out / ".jo-work", settings=Settings(model=model, **settings)) == 0
        return calls["detect"] - before["detect"], calls["render"] - before["render"]

    assert run() == (1, 1)
    assert run() == (0, 0), "finished video is skipped"
    (out / "clip.mp4").write_bytes(b"tampered")
    assert run() == (0, 1), "a changed output is rendered again from the saved faces"
    assert (out / "clip.mp4").read_bytes() == b"output"
    assert run(blocks=4) == (0, 1)
    assert run(blocks=4) == (0, 0)

    meta = json.loads((out / "clip.meta.json").read_text(encoding="utf-8"))
    (out / "clip.manual.json").write_text(json.dumps({"input_sha256": meta["input_sha256"], "faces_sha256": meta["faces_sha256"],
                                                      "add": [], "remove": [], "approved": True}), encoding="utf-8")
    assert run(blocks=4) == (0, 0), "approving alone must not render"
    assert json.loads((out / "STATUS.json").read_text(encoding="utf-8"))["releasable"] is True

    assert run(blocks=4, detect_every=2) == (1, 1), "a detection setting invalidates saved faces"
    assert json.loads((out / "clip.manual.json").read_text(encoding="utf-8"))["approved"] is False, "a render revokes approval"
    assert json.loads((out / "STATUS.json").read_text(encoding="utf-8"))["releasable"] is False
    assert run(blocks=4, detect_every=2) == (0, 0)
    assert json.loads((out / "STATUS.json").read_text(encoding="utf-8"))["releasable"] is False

    # Killed after rendering but before meta is written: the next run must not skip.
    (out / "clip.meta.json").unlink()
    assert run(blocks=4, detect_every=2) == (1, 1)


def test_unreadable_video_is_reported_with_a_reason(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in"
    source.mkdir()
    (source / "bad.mp4").write_bytes(b"not a video")
    model = tmp_path / "model"
    model.write_bytes(b"model")
    monkeypatch.setattr("jo.runner.resolve_tool", lambda name: name)

    def probe(*args, **kwargs):
        raise RuntimeError("no video stream")

    monkeypatch.setattr("jo.runner._probe", probe)
    out = tmp_path / "out"
    assert batch(source, out, settings=Settings(model=model)) == 1
    assert "실패 bad.mp4: no video stream" in capsys.readouterr().out
    assert not (out / "bad.mp4").exists()


def test_detect_every_runs_the_detector_on_every_nth_frame(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from jo import detect
    from jo.metrics import Box

    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    for _ in range(7):
        writer.write(np.zeros((32, 32, 3), np.uint8))
    writer.release()

    class Always:
        def detect(self, image):
            return [Box(0, 0, 4, 4, .9)]

    monkeypatch.setattr(detect, "CHUNK_FRAMES", 4)
    monkeypatch.setattr(detect, "probe_frames", lambda path: range(7))
    monkeypatch.setattr(detect, "create_detector", lambda *a, **k: Always())
    found = detect.detect_video(video, tmp_path / "job", model="m", every=3)
    assert [f for f, boxes in found.items() if boxes] == [0, 3, 6]


def test_interrupted_or_failed_job_keeps_no_full_resolution_picture(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"input")
    out, model = tmp_path / "out", tmp_path / "model.onnx"
    model.write_bytes(b"model")
    kept = []

    def build(video, detections, job, **kwargs):
        (job / "background.npy").write_bytes(b"full resolution")
        kept.append(job)
        raise kept_error

    monkeypatch.setattr("jo.runner._probe", lambda *a, **k: ({"width": 16, "height": 16}, {}))
    monkeypatch.setattr("jo.runner.detect_video", lambda *a, **k: {0: []})
    monkeypatch.setattr("jo.runner.build_faces", build)
    for kept_error in (RuntimeError("boom"), KeyboardInterrupt()):
        try:
            assert run_one(source, out_dir=out, work_dir=out / ".jo-work", settings=Settings(model=model)) == 1
        except KeyboardInterrupt:
            pass
        assert kept[-1].is_dir() and not (kept[-1] / "background.npy").exists()


def test_review_criteria_come_from_the_config(tmp_path):
    config = tmp_path / "jo.toml"
    config.write_text("review_score = 0.3\nreview_ignore_edge = false\n", encoding="utf-8")
    settings = load_settings(config)
    assert (settings.review_score, settings.review_ignore_edge) == (.3, False)
    config.write_text("review_score = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="review_score"):
        load_settings(config)


def test_release_gate_is_closed_before_rendering_and_zero_detections_are_named(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"input")
    out, model = tmp_path / "out", tmp_path / "model.onnx"
    model.write_bytes(b"model")
    settings = Settings(model=model)
    seen, fail = [], []
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))

    def render(*args, **kwargs):
        if (out / "clip.manual.json").is_file():
            seen.append((read("STATUS.json")["releasable"], read("STATUS.json")["videos"]["clip.mp4"]["releasable"],
                         read("clip.manual.json")["approved"]))
        if fail:
            raise RuntimeError("render died")
        args[1].write_bytes(b"output")

    monkeypatch.setattr("jo.runner._probe", lambda *a, **k: ({"width": 16, "height": 16, "avg_frame_rate": "1/1"}, {}))
    monkeypatch.setattr("jo.runner.detect_video", lambda *a, **k: {0: []})
    monkeypatch.setattr("jo.runner.build_faces", lambda *a, **k: ({0: []}, []))
    monkeypatch.setattr("jo.runner.run_pipeline", render)
    monkeypatch.setattr("jo.runner.write_report", lambda *a, **k: None)
    run = lambda: run_one(source, out_dir=out, work_dir=out / ".jo-work", settings=settings)

    assert run() == 0
    assert read("STATUS.json")["videos"]["clip.mp4"]["reasons"] == ["no_detections"]
    meta = read("clip.meta.json")
    manual = {"input_sha256": meta["input_sha256"], "faces_sha256": meta["faces_sha256"], "add": [], "remove": [], "approved": True}
    (out / "clip.manual.json").write_text(json.dumps(manual), encoding="utf-8")
    assert run() == 0
    assert read("STATUS.json")["releasable"] is True, "naming zero detections must not block an approved video"

    (out / "clip.mp4").unlink()
    fail.append(True)
    assert run() == 1
    assert seen == [(False, False, False)], "gate and approval are closed before the output can change"
    assert read("clip.manual.json")["approved"] is False
