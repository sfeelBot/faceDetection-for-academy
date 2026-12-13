import json
import subprocess
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from jo.__main__ import main
from jo.cli import load_settings
from jo.ffmpeg import resolve_tool
from jo.gui import (NEEDS_RENDER, App, Frames, add_box, approval_reason, canvas_to_video, child_command, remove_box,
                    video_to_canvas, write_settings)
from jo.report import apply_corrections, corrections_sha, load_manual
from jo.runner import Settings, _manifest, sha256


def test_letterboxed_coordinate_mapping_round_trip():
    view = (1000, 600)
    video = (1920, 1080)
    assert video_to_canvas((960, 540), video, view) == (500, 300)
    assert video_to_canvas((0, 0), video, view) == (0, 18.75)
    assert canvas_to_video((500, 300), video, view) == (960, 540)


def test_added_box_survives_the_existing_schema_and_revokes_approval(tmp_path):
    manual = {"input_sha256": "i", "faces_sha256": "f", "add": [], "remove": [], "approved": True}
    changed = add_box(manual, 2, 4, [10, 20, 30, 40])
    assert changed["approved"] is False and manual["add"] == []
    path = tmp_path / "clip.manual.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert apply_corrections({}, load_manual(path), 6, 100, 100)[3][0]["source"] == "manual"


def test_removing_a_moving_box_follows_its_track_and_a_manual_box_is_dropped():
    faces = {str(f): [{"box": [10 + 40 * f, 10, 40 + 40 * f, 40], "source": "detected", "score": .9, "track_id": 7}]
             for f in range(3)}
    empty = {"input_sha256": "i", "faces_sha256": "f", "add": [], "remove": [], "approved": False}
    changed = remove_box(empty, faces, faces["0"][0], 0, 0, 2)
    assert all(not boxes for boxes in apply_corrections(faces, changed, 3, 200, 100).values())
    added = add_box(empty, 0, 2, [1, 1, 20, 20])
    assert remove_box(added, faces, {"source": "manual", "box": [1, 1, 20, 20]}, 1, 1, 1)["add"] == []


def test_settings_toml_round_trip_with_windows_unicode_path(tmp_path):
    model = tmp_path / "모델 폴더" / "face model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"model")
    path = tmp_path / "jo.toml"
    write_settings(path, {"model": model, "blocks": 4, "codec": "libx264", "workers": 2,
                          "x264_threads": 3, "detect_every": 2, "review_score": .7,
                          "review_ignore_edge": False})
    settings = load_settings(path)
    assert settings.model == model.resolve()
    assert settings.blocks == 4 and settings.detect_every == 2 and settings.review_ignore_edge is False


def test_child_command_source_and_frozen():
    source = child_command(Path("in"), Path("out"), Path("cfg"), frozen=False, executable="python.exe")
    assert source[:4] == ["python.exe", "-m", "jo", "blur"]
    frozen = child_command(Path("in"), Path("out"), Path("cfg"), frozen=True, executable="app.exe")
    assert frozen[:2] == ["app.exe", "blur"]


def test_approval_needs_every_span_checked_and_the_edits_rendered():
    manual = {"add": [], "remove": []}
    meta = {"rendered_corrections_sha256": corrections_sha(manual)}
    assert approval_reason(manual, meta, 2, 3)
    assert approval_reason(manual, meta, 3, 3) is None
    assert approval_reason({"add": [{"from": 0, "to": 0, "box": [1, 1, 9, 9]}], "remove": []}, meta, 3, 3) == NEEDS_RENDER


def test_no_arguments_open_the_window_and_arguments_run_the_command_line(monkeypatch):
    called = []
    monkeypatch.setattr("jo.gui.run", lambda: called.append("gui") or 0)
    monkeypatch.setattr("jo.cli.main", lambda argv: called.append(argv) or 0)
    assert main([]) == 0 and main(["blur", "a", "b"]) == 0
    assert called == ["gui", ["blur", "a", "b"]]


def test_frame_reader_returns_exactly_the_requested_frame(tmp_path):
    video = tmp_path / "프레임.mp4"
    subprocess.run([resolve_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30",
                    "-frames:v", "400", "-c:v", "libx264", "-g", "250", "-bf", "3", "-pix_fmt", "yuv420p", str(video)],
                   check=True)
    capture = cv2.VideoCapture(str(video))
    expected = []
    while (read := capture.read())[0]:
        expected.append(read[1])
    capture.release()
    reader = Frames(video)
    try:
        for index in (0, 1, 2, 2, 399, 5, 260, 259, 120, 121, 200, 0):
            assert np.array_equal(reader.read(index), expected[index]), index
        assert reader.read(400) is None
        assert np.array_equal(reader.read(3), expected[3])
    finally:
        reader.close()


def test_manifest_hashes_the_executable_when_frozen(tmp_path, monkeypatch):
    source, executable = tmp_path / "clip.mp4", tmp_path / "app.exe"
    source.write_bytes(b"video")
    executable.write_bytes(b"program")
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(executable))
    assert list(_manifest(source, Settings(model=tmp_path / "none.onnx"))["source"]) == ["app.exe"]


def test_config_without_a_model_uses_the_default_beside_the_program(tmp_path):
    path = tmp_path / "jo.toml"
    write_settings(path, {"blocks": 4})
    assert load_settings(path).model == load_settings().model


@pytest.fixture(scope="module")
def tcl():
    """One interpreter for the module: creating Tk repeatedly fails now and then on Windows."""
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tmp_path, monkeypatch, tcl):
    """A hidden window over one processed video with no detections; dialogs are recorded."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    asked, shown, answer = [], [], [True]
    monkeypatch.setattr("jo.gui.messagebox.askyesno", lambda *a, **k: asked.append(a) or answer[0])
    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(f"jo.gui.messagebox.{name}", lambda *a, **k: shown.append(a))
    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    (source / "a.mp4").write_bytes(b"input")
    writer = cv2.VideoWriter(str(out / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(12):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    (out / "a.faces.json").write_text(json.dumps({str(f): [] for f in range(12)}), encoding="utf-8")
    meta = {"input_sha256": "i", "faces_sha256": sha256(out / "a.faces.json"), "output_sha256": sha256(out / "a.mp4"),
            "frames": 12, "width": 64, "height": 48, "fps": 10.0, "scene_breaks": [],
            "render": {"blocks": 8, "codec": "libx264"}, "rendered_corrections_sha256": corrections_sha({})}
    (out / "a.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "STATUS.json").write_text(json.dumps({"releasable": True, "videos": {
        "a.mp4": {"status": "reviewed", "releasable": True, "reasons": ["no_detections"]}}}), encoding="utf-8")
    root = tk.Toplevel(tcl)
    root.withdraw()
    app = App(root)
    app.source_dir.set(str(source))
    app.output_dir.set(str(out))
    app.refresh()
    yield SimpleNamespace(app=app, source=source, out=out, meta=meta, asked=asked, shown=shown, answer=answer,
                          open=lambda: app.open_review("a.mp4", source, out))
    app._drop_review()
    root.destroy()


def test_review_is_refused_when_the_output_is_not_the_rendered_one(window):
    with (window.out / "a.mp4").open("ab") as stream:
        stream.write(b"changed")
    assert window.open() is False and window.app.review is None and window.shown


def test_stale_corrections_are_set_aside_only_on_request_and_never_overwrite(window):
    path, older = window.out / "a.manual.json", window.out / "a.manual.json.bak"
    stale = json.dumps({"input_sha256": "old", "faces_sha256": "old", "add": [{"from": 0, "to": 0, "box": [1, 1, 9, 9]}],
                        "remove": [], "approved": True})
    path.write_text(stale, encoding="utf-8")
    older.write_text("keep", encoding="utf-8")
    window.answer[0] = False
    assert window.open() is False and path.read_text(encoding="utf-8") == stale
    window.answer[0] = True
    assert window.open() is True
    assert not path.exists() and older.read_text(encoding="utf-8") == "keep"
    assert (window.out / "a.manual.json.bak2").read_text(encoding="utf-8") == stale
    assert window.app.review["manual"]["add"] == [] and window.app.review["manual"]["approved"] is False
    assert json.loads((window.out / "STATUS.json").read_text(encoding="utf-8"))["releasable"] is False


def test_checks_are_cleared_when_the_render_settings_changed(window):
    path = window.out / "a.review.json"
    saved = {"faces_sha256": window.meta["faces_sha256"], "render": {"blocks": 4, "codec": "libx264"}, "checked": ["x"]}
    path.write_text(json.dumps(saved), encoding="utf-8")
    window.open()
    assert window.app.review["checked"] == set()
    assert json.loads(path.read_text(encoding="utf-8")) == {**saved, "render": window.meta["render"], "checked": []}
    path.write_text(json.dumps({**saved, "render": window.meta["render"]}), encoding="utf-8")
    window.open()
    assert window.app.review["checked"] == {"x"}


def test_nothing_can_be_checked_while_corrections_are_not_rendered(window):
    window.meta["rendered_corrections_sha256"] = "older"
    (window.out / "a.meta.json").write_text(json.dumps(window.meta), encoding="utf-8")
    window.open()
    app = window.app
    app.review["spans"] = [{"start": 0, "end": 1, "reasons": ["low_score"], "box": [1, 1, 9, 9]}]
    app.selected = 0
    app._show_review()
    assert str(app.confirm_button["state"]) == "disabled"
    app._confirm_next()
    app._toggle_checked(0)
    assert app.review["checked"] == set()


def test_approval_of_zero_boxes_needs_a_second_confirmation_and_ignores_unsaved_settings(window, monkeypatch):
    app = window.app
    model = window.out.parent / "model.onnx"
    model.write_bytes(b"model")
    app.fields["model"].set(str(model))
    assert app._save_settings()
    window.open()
    assert "검출 0건" in app.span_title["text"]
    started = []

    def popen(command, **kwargs):
        started.append(command)
        raise OSError("not run in tests")

    monkeypatch.setattr("jo.gui.subprocess.Popen", popen)
    monkeypatch.setattr("jo.gui.resolve_tool", lambda name: name)
    app.fields["blocks"].set("4")  # typed but not saved
    window.answer[0] = False
    app.approve()
    assert window.asked and not started and not (window.out / "a.manual.json").exists()
    window.answer[0] = True
    app.approve()
    assert started and load_settings(app.config).blocks == 8 and app.fields["blocks"].get() == "4"
    assert load_manual(window.out / "a.manual.json")["approved"] is True


def test_counts_are_not_written_and_a_style_change_blocks_approval(window):
    app = window.app
    model = window.out.parent / "model.onnx"
    model.write_bytes(b"model")
    app.fields["model"].set(str(model))
    assert "workers" not in app.fields and "x264_threads" not in app.fields
    assert app._save_settings()
    text = app.config.read_text(encoding="utf-8")
    assert "workers" not in text and "x264_threads" not in text and load_settings(app.config).style == "mosaic"
    window.open()
    assert str(app.approve_button["state"]) == "normal"
    app.fields["style"].set("블러")
    app._save_and_reload()
    assert load_settings(app.config).style == "blur"
    assert str(app.approve_button["state"]) == "disabled" and "다시 렌더" in app.reason_label["text"]
    assert app._write_applied_settings()
    text = app.config.read_text(encoding="utf-8")
    assert "workers" not in text and "x264_threads" not in text and load_settings(app.config).style == "blur"


def test_review_lists_spans_in_time_order(window):
    box = lambda score: [{"box": [20, 20, 40, 40], "source": "detected", "score": score, "track_id": 1}]
    frames = {str(f): [] for f in range(200)}
    frames["5"] = frames["6"] = box(.9)  # a count change, which the report would list after the low scores
    for frame in range(150, 160):
        frames[str(frame)] = box(.1)
    path = window.out / "a.faces.json"
    path.write_text(json.dumps(frames), encoding="utf-8")
    window.meta.update(faces_sha256=sha256(path), frames=200)
    (window.out / "a.meta.json").write_text(json.dumps(window.meta), encoding="utf-8")
    assert window.open()
    starts = [span["start"] for span in window.app.review["spans"]]
    assert len(starts) > 1 and starts == sorted(starts)
