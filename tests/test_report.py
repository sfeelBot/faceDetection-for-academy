import base64
import json

import cv2
import numpy as np
import pytest

from jo.report import apply_corrections, load_manual, suspect_spans, write_report


def box(x1=10, y1=10, x2=30, y2=30, *, source="detected", score=.9, track_id=1):
    return {"box": [x1, y1, x2, y2], "source": source, "score": score, "track_id": track_id}


def spans_of(faces, frame_count, fps=1, **kwargs):
    return suspect_spans(faces, frame_count, fps, width=1000, height=1000, **kwargs)


def test_low_score_and_box_count_changes_are_the_only_reasons():
    faces = {"0": [box(100, 100, 200, 200, score=.4)], "1": [box(100, 100, 200, 200, source="held", score=None)],
             "100": [box(100, 100, 200, 200)]}
    spans = spans_of(faces, 101)
    assert [(s["start"], s["end"], s["reasons"]) for s in spans] == [
        (0, 2, ["low_score", "count_change"]), (100, 100, ["count_change"])]
    assert spans_of({"0": [box(100, 100, 200, 200, score=.4)]}, 1, score=.3) == []


def test_count_change_of_a_box_at_the_frame_edge_can_be_ignored():
    faces = {"1": [box(100, 960, 160, 1000)]}
    assert spans_of(faces, 3) == []
    assert spans_of(faces, 3, ignore_edge=False)[0]["reasons"] == ["count_change"]


def test_a_scene_break_is_not_a_count_change():
    faces = {"1": [box(100, 100, 200, 200)]}
    assert spans_of(faces, 2, scene_breaks=[1]) == []


def test_apply_corrections_validates_ranges_and_removes_by_iou():
    faces = {"0": [box()], "1": [box()]}
    manual = {"input_sha256": "i", "faces_sha256": "f", "add": [{"from": 1, "to": 1, "box": [40, 40, 50, 50]}],
              "remove": [{"from": 0, "to": 0, "box": [11, 11, 29, 29]}], "approved": False}
    result = apply_corrections(faces, manual, frame_count=2, width=100, height=100)
    assert result[0] == []
    assert [item["source"] for item in result[1]] == ["detected", "manual"]
    with pytest.raises(ValueError):
        apply_corrections(faces, {**manual, "add": [{"from": -1, "to": 1, "box": [1, 1, 2, 2]}]}, 2, 100, 100)


def test_load_manual_rejects_unknown_keys(tmp_path):
    path = tmp_path / "manual.json"
    path.write_text(json.dumps({"input_sha256": "x", "faces_sha256": "y", "add": [], "remove": [], "approved": False,
                                "unexpected": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_manual(path)


def test_write_report_is_self_contained_and_escapes_video_name(tmp_path):
    video = tmp_path / "clip&.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 2, (32, 24))
    for value in (20, 80, 140):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    output = tmp_path / "report.html"
    write_report(output, video, [{"start": 0, "end": 2, "reasons": ["low_score"], "box": [4, 3, 20, 20]}],
                 {"frames": 3, "boxes": 1, "source_counts": {"detected": 1}, "input_sha256": "i", "faces_sha256": "f"})
    html = output.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "clip&amp;.avi" in html
    assert "data:image/jpeg;base64," in html
    assert "href='clip%26.avi'" in html
    assert '&quot;input_sha256&quot;: &quot;i&quot;' in html and '&quot;faces_sha256&quot;: &quot;f&quot;' in html


def test_far_apart_events_at_one_place_stay_separate_spans():
    faces = {str(f): [box(100, 100, 200, 200, score=.2)] for f in (0, 20, 200)}
    spans = [s for s in spans_of(faces, 201) if "low_score" in s["reasons"]]
    assert sorted((s["start"], s["end"]) for s in spans) == [(0, 21), (200, 200)]


def test_approval_needs_matching_hashes_and_a_prior_render_and_reuse_skips_detection(tmp_path, monkeypatch):
    from jo.metrics import Box
    from jo.recheck import TrackedBox
    from jo.report import corrections_sha
    from jo.runner import Settings, run_one
    source = tmp_path / "v.mp4"
    source.write_bytes(b"video")
    detections = []
    model = tmp_path / "model.onnx"; model.write_bytes(b"model")
    monkeypatch.setattr("jo.runner.detect_video", lambda *a, **k: detections.append(1) or {0: []})
    monkeypatch.setattr("jo.runner.build_faces", lambda *a, **k: ({0: [TrackedBox(Box(1, 1, 8, 8, .9), "detected", .9, 1)]}, []))
    monkeypatch.setattr("jo.runner._probe", lambda *a, **k: ({"width": 16, "height": 16, "avg_frame_rate": "1/1"}, {}))
    monkeypatch.setattr("jo.runner.run_pipeline", lambda _i, output, **k: output.write_bytes(b"out"))
    monkeypatch.setattr("jo.runner.write_report", lambda *a, **k: None)
    out = tmp_path / "out"

    def status():
        return json.loads((out / "STATUS.json").read_text(encoding="utf-8"))

    assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model)) == 0
    meta = json.loads((out / "v.meta.json").read_text(encoding="utf-8"))
    manual = {"input_sha256": meta["input_sha256"], "faces_sha256": meta["faces_sha256"],
              "add": [{"from": 0, "to": 0, "box": [2, 2, 6, 6]}], "remove": [], "approved": True}
    path = out / "v.manual.json"
    path.write_text(json.dumps(manual), encoding="utf-8")
    assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model)) == 0  # corrections were never rendered before this approval
    assert status()["releasable"] is False and status()["videos"]["v.mp4"]["reasons"] == ["corrections_not_rendered"]
    assert json.loads(path.read_text(encoding="utf-8"))["approved"] is False, "the render revoked the approval"
    assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model)) == 0
    assert status()["releasable"] is False
    path.write_text(json.dumps(manual), encoding="utf-8")  # approve the output that now exists
    assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model)) == 0
    assert status()["releasable"] is True
    for key in ("input_sha256", "faces_sha256"):
        path.write_text(json.dumps({**manual, key: "stale"}), encoding="utf-8")
        assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model)) == 0
        assert status()["releasable"] is False
    assert detections == [1], "matching meta must skip detection"
    assert json.loads((out / "v.meta.json").read_text())["rendered_corrections_sha256"] == corrections_sha(manual)
    path.write_text("{broken", encoding="utf-8")
    assert run_one(source, out_dir=out, work_dir=tmp_path / "work", settings=Settings(model=model), redetect=True) == 1
    assert detections == [1], "broken manual file must fail before detection"


def test_thumbnail_follows_the_boxes_of_the_picked_frame(tmp_path):
    video = tmp_path / "move.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 2, (200, 100))
    for _ in range(3):
        writer.write(np.zeros((100, 200, 3), np.uint8))
    writer.release()
    spans = [{"start": 0, "end": 2, "reasons": ["held"], "box": [10, 10, 190, 40]}]
    boxes = {0: [{"box": [10, 10, 30, 30]}], 2: [{"box": [170, 10, 190, 40]}]}
    output = tmp_path / "r.html"
    write_report(output, video, spans, {}, boxes)
    sizes = [cv2.imdecode(np.frombuffer(base64.b64decode(part.split("'")[0]), np.uint8), 1).shape[1]
             for part in output.read_text(encoding="utf-8").split("base64,")[1:]]
    assert sizes[0] < sizes[1] and sizes[2] < sizes[1], "frames with a box crop around it; the other falls back to the union"
