import numpy as np
import pytest

from jo.detectors import UltraFaceDetector, TiledDetector, nms, restore_tile_boxes
from jo.metrics import Box


def test_tile_coordinates_restore_and_merge():
    assert restore_tile_boxes([Box(2, 3, 10, 12, .9)], 100, 50, 120, 80) == [Box(102, 53, 110, 62, .9)]
    class D:
        provider = "cpu"; fallback_reason = None
        def detect(self, image): return [Box(1, 1, 10, 10, .9)]
    result = TiledDetector(D(), tile_size=(40, 40), overlap=.2).detect(np.zeros((60, 60, 3), np.uint8))
    assert result
    assert all(0 <= b.x1 < b.x2 <= 59 for b in result)


def test_nms_keeps_highest_score_for_overlap():
    result = nms([Box(0, 0, 20, 20, .4), Box(1, 1, 21, 21, .9), Box(50, 50, 60, 60, .2)])
    assert result == [Box(1, 1, 21, 21, .9), Box(50, 50, 60, 60, .2)]


def test_vectorized_nms_matches_greedy_reference():
    boxes = [Box(0, 0, 20, 20, .4), Box(1, 1, 21, 21, .9),
             Box(50, 50, 60, 60, .2), Box(51, 51, 61, 61, .1), Box(0, 0, 0, 4, .99)]
    expected = []
    remaining = sorted((b for b in boxes if b.x2 > b.x1 and b.y2 > b.y1),
                       key=lambda b: b.score, reverse=True)
    while remaining:
        head, remaining = remaining[0], remaining[1:]
        expected.append(head)
        remaining = [b for b in remaining if __import__('jo.metrics', fromlist=['iou']).iou(head, b) <= .1]
    assert nms(boxes) == expected


def test_two_by_two_tiling_uses_four_tiles_with_20_percent_pixel_overlap():
    calls = []
    class D:
        provider = "cpu"; fallback_reason = None
        def detect(self, image):
            code = int(image[0, 0, 2])
            calls.append((int(image[0, 0, 0]) + 256 * (code % 8),
                          int(image[0, 0, 1]) + 256 * (code // 8), image.shape[:2]))
            return []

    image = np.zeros((1080, 1920, 3), np.uint8)
    image[:, :, 0] = np.arange(1920, dtype=np.uint16) % 256
    image[:, :, 1] = (np.arange(1080, dtype=np.uint16)[:, None]) % 256
    image[:, :, 2] = ((np.arange(1920, dtype=np.uint16) // 256)[None, :] +
                      8 * (np.arange(1080, dtype=np.uint16)[:, None] // 256)).astype(np.uint8)
    TiledDetector(D(), tile_size=(600, 1067), overlap=.2, grid=(2, 2)).detect(image)
    assert len(calls) == 4
    origins = {(x, y) for x, y, _ in calls}
    assert origins == {(0, 0), (853, 0), (0, 480), (853, 480)}
    assert 600 - 480 == 120
    assert 1067 - 853 == 214


def test_default_two_by_two_tile_size_overlaps_1920x1080():
    from jo import detectors
    assert detectors.TiledDetector.__init__
    assert detectors._TWO_BY_TWO_TILE_SIZE == (600, 1067)


def test_onnx_provider_failure_falls_back(monkeypatch, tmp_path):
    from jo import detectors
    class Session:
        def get_providers(self): return ["CPUExecutionProvider"]
        def get_inputs(self): return [type("I", (), {"name":"input", "shape":[1,3,240,320]})()]
    calls = []
    def factory(path, providers):
        calls.append(providers)
        if providers[0] == "DmlExecutionProvider": raise RuntimeError("dml unavailable")
        return Session()
    monkeypatch.setattr(detectors, "_providers", lambda provider: ["DmlExecutionProvider", "CPUExecutionProvider"])
    detector = detectors.UltraFaceDetector(tmp_path / "x.onnx", provider="dml", session_factory=factory)
    assert detector.provider == "cpu"
    assert "dml unavailable" in detector.fallback_reason
    assert calls[-1] == ["CPUExecutionProvider"]


def test_ultraface_converts_bgr_input_to_rgb_before_normalization(tmp_path):
    captured = []

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [type("I", (), {"name": "input", "shape": [1, 3, 1, 1]})()]

        def run(self, _, inputs):
            captured.append(inputs["input"])
            return [np.empty((1, 0, 2), dtype=np.float32), np.empty((1, 0, 4), dtype=np.float32)]

    detector = UltraFaceDetector(tmp_path / "x.onnx", long_side=1, session_factory=lambda *_args, **_kwargs: Session())
    detector.detect(np.array([[[1, 2, 3]]], dtype=np.uint8))

    assert captured[0].reshape(3) == pytest.approx([(3 - 127) / 128, (2 - 127) / 128, (1 - 127) / 128])


def test_scrfd_decodes_logits_distance_heads_and_removes_padding(tmp_path):
    from jo.detectors import ScrfdDetector

    class Session:
        def get_providers(self): return ["CPUExecutionProvider"]
        def get_inputs(self): return [type("I", (), {"name": "input.1", "shape": [1, 3, "?", "?"]})()]
        def run(self, _, inputs):
            assert inputs["input.1"].shape == (1, 3, 32, 32)
            scores = [np.full((1, 32, 1), -20, np.float32), np.full((1, 8, 1), -20, np.float32), np.full((1, 2, 1), -20, np.float32)]
            boxes = [np.zeros((1, 32, 4), np.float32), np.zeros((1, 8, 4), np.float32), np.zeros((1, 2, 4), np.float32)]
            kps = [np.zeros((1, 32, 10), np.float32), np.zeros((1, 8, 10), np.float32), np.zeros((1, 2, 10), np.float32)]
            scores[0][0, 1, 0] = 10
            boxes[0][0, 1] = [2, 2, 2, 2]
            return scores + boxes + kps

    detector = ScrfdDetector(tmp_path / "scrfd_500m.onnx", long_side=20,
                             confidence=.5, session_factory=lambda *_a, **_k: Session())
    result = detector.detect(np.zeros((20, 20, 3), np.uint8))
    assert result[0] == Box(0, 0, 16, 16, result[0].score)
    assert result[0].score == pytest.approx(1.0, abs=1e-4)


def test_yolo_fixed_output_decodes_letterbox_and_sigmoid(tmp_path):
    from jo.detectors import YoloFaceDetector

    captured = []
    class Session:
        def get_providers(self): return ["CPUExecutionProvider"]
        def get_inputs(self): return [type("I", (), {"name": "images", "shape": [1, 3, 640, 640]})()]
        def run(self, _, inputs):
            captured.append(inputs["images"])
            output = np.zeros((1, 5, 8400), np.float32)
            output[0, :, 0] = [320, 320, 160, 160, 10]
            return [output]

    detector = YoloFaceDetector(tmp_path / "yolov8n-face-lindevs.onnx",
                                confidence=.5, session_factory=lambda *_a, **_k: Session())
    result = detector.detect(np.zeros((320, 640, 3), np.uint8))
    assert captured[0].shape == (1, 3, 640, 640)
    assert result[0] == Box(240, 80, 400, 240, result[0].score)
    assert result[0].score == pytest.approx(1.0, abs=1e-4)


def test_dfl_uses_softmax_distance_and_dynamic_long_side_with_top_left_padding(tmp_path):
    from jo.detectors import YoloFaceDetector

    class Session:
        def get_providers(self): return ["CPUExecutionProvider"]
        def get_inputs(self): return [type("I", (), {"name": "images", "shape": [1, 3, "?", "?"]})()]
        def run(self, _, inputs):
            assert inputs["images"].shape == (1, 3, 32, 32)
            head = np.full((1, 80, 4, 8), -20, np.float32)
            head[0, 64, 0, 0] = 10
            # one-hot logits: expected distance is bin 2, not sigmoid-weighted bins
            for channel in range(4):
                head[0, channel * 16 + 2, 0, 0] = 10
            return [head]

    detector = YoloFaceDetector(tmp_path / "yolov8n-face-derronqi.onnx", long_side=32,
                                confidence=.5, session_factory=lambda *_a, **_k: Session())
    result = detector.detect(np.zeros((20, 40, 3), np.uint8))
    assert result[0] == Box(0, 0, 25, 19, result[0].score)


def test_create_detector_routes_scrfd_and_both_yolo_heads(monkeypatch, tmp_path):
    from jo.detectors import ScrfdDetector, YoloFaceDetector, create_detector
    calls = []
    monkeypatch.setattr("jo.detectors.ScrfdDetector", lambda *a, **k: calls.append("scrfd") or "scrfd")
    monkeypatch.setattr("jo.detectors.YoloFaceDetector", lambda *a, **k: calls.append("yolo") or "yolo")
    assert create_detector(tmp_path / "scrfd_2.5g.onnx") == "scrfd"
    assert create_detector(tmp_path / "yolov8n-face-lindevs.onnx") == "yolo"
    assert calls == ["scrfd", "yolo"]
