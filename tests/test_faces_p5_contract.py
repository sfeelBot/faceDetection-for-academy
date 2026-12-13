import cv2
import numpy as np

from jo.faces import build_faces
from jo.metrics import Box
from jo.recheck import TrackedBox


def _video(path, count=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for index in range(count):
        frame = np.zeros((48, 64, 3), np.uint8)
        cv2.rectangle(frame, (10 + index // 4, 10), (25 + index // 4, 25), (20, 120, 220), -1)
        writer.write(frame)
    writer.release()


def test_build_faces_rechecks_and_reuses_evidence_cache(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    _video(video)
    detections = {i: [Box(10 + i // 4, 10, 25 + i // 4, 25, .9)] for i in range(12)}
    calls = []

    class FakeDetector:
        def detect(self, image):
            calls.append(image.shape)
            return [Box(0, 0, min(15, image.shape[1]), min(15, image.shape[0]), .9)]

    monkeypatch.setattr("jo.faces.link_detections_tracked", lambda *args, **kwargs: {
        i: [TrackedBox(detections[i][0], "held", None, 1)] for i in range(12)
    })
    result, rejected = build_faces(video, detections, tmp_path / "job", detector=FakeDetector())
    assert result
    assert rejected == []
    assert calls, "evidence crop re-detection was not executed"
    evidence = tmp_path / "job" / "evidence.jsonl"
    background = tmp_path / "job" / "background.npy"
    assert evidence.exists() and background.exists()
    before = len(calls)
    build_faces(video, detections, tmp_path / "job", detector=FakeDetector())
    assert len(calls) == before, "cached evidence should be reused"
    # A kill during a write leaves a torn last line; the job must still resume, and keep resuming.
    whole = evidence.read_text(encoding="utf-8")
    evidence.write_text(whole[:-20], encoding="utf-8")
    for _ in range(2):
        again, _ = build_faces(video, detections, tmp_path / "job", detector=FakeDetector())
        assert again == result
    assert len(calls) == before + 1, "only the torn row is redone"
