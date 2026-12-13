"""Face detector adapters and deterministic tiled inference helpers."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from .metrics import Box, iou

LOG = logging.getLogger(__name__)
_TWO_BY_TWO_TILE_SIZE = (600, 1067)


def nms(boxes: Iterable[Box], threshold: float = 0.1) -> list[Box]:
    valid = [b for b in boxes if b.x2 > b.x1 and b.y2 > b.y1]
    if not valid:
        return []
    order = np.argsort(-np.asarray([b.score for b in valid], dtype=np.float64), kind="stable")
    coords = np.asarray([[b.x1, b.y1, b.x2, b.y2] for b in valid], dtype=np.float64)
    areas = np.maximum(0, coords[:, 2] - coords[:, 0]) * np.maximum(0, coords[:, 3] - coords[:, 1])
    kept: list[Box] = []
    while order.size:
        head_index = int(order[0])
        kept.append(valid[head_index])
        rest = order[1:]
        if not rest.size:
            break
        intersection_x1 = np.maximum(coords[head_index, 0], coords[rest, 0])
        intersection_y1 = np.maximum(coords[head_index, 1], coords[rest, 1])
        intersection_x2 = np.minimum(coords[head_index, 2], coords[rest, 2])
        intersection_y2 = np.minimum(coords[head_index, 3], coords[rest, 3])
        intersection = (np.maximum(0, intersection_x2 - intersection_x1) *
                        np.maximum(0, intersection_y2 - intersection_y1))
        union = areas[head_index] + areas[rest] - intersection
        overlaps = np.divide(intersection, union, out=np.zeros_like(intersection), where=union != 0)
        order = rest[overlaps <= threshold]
    return kept


def restore_tile_boxes(boxes: Iterable[Box], origin_x: int, origin_y: int,
                       image_width: int, image_height: int) -> list[Box]:
    return [Box(b.x1 + origin_x, b.y1 + origin_y, b.x2 + origin_x,
                b.y2 + origin_y, b.score).clamp(image_width, image_height)
            for b in boxes]


class Detector:
    """Common detector interface. Input images are OpenCV BGR arrays."""

    provider: str = "cpu"
    fallback_reason: str | None = None

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        raise NotImplementedError


def _providers(requested: str) -> list[str]:
    import onnxruntime as ort
    wanted = "DmlExecutionProvider" if requested.lower() in {"dml", "directml"} else "CPUExecutionProvider"
    return [wanted, "CPUExecutionProvider"] if wanted != "CPUExecutionProvider" else [wanted]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


def _restore_letterbox(box: tuple[float, float, float, float], width: int, height: int,
                       input_size: int = 640) -> tuple[float, float, float, float]:
    scale = min(input_size / width, input_size / height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    pad_x, pad_y = (input_size - resized_w) / 2, (input_size - resized_h) / 2
    x1, y1, x2, y2 = box
    return ((x1 - pad_x) / scale, (y1 - pad_y) / scale,
            (x2 - pad_x) / scale, (y2 - pad_y) / scale)


class _OnnxDetector(Detector):
    def _open_session(self, model: str | Path, provider: str, session_factory: Callable[..., Any] | None):
        if session_factory is None:
            import onnxruntime as ort
            session_factory = ort.InferenceSession
        requested = _providers(provider)
        try:
            session = session_factory(str(model), providers=requested)
            active = session.get_providers()
            self.provider = "dml" if requested[0] == "DmlExecutionProvider" and "DmlExecutionProvider" in active else "cpu"
            self.fallback_reason = None
        except Exception as exc:
            if requested[0] == "CPUExecutionProvider":
                raise
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            session = session_factory(str(model), providers=["CPUExecutionProvider"])
            self.provider = "cpu"
        return session


class ScrfdDetector(_OnnxDetector):
    """SCRFD decoder for the exported three-stride, two-anchor ONNX heads."""
    strides = (8, 16, 32)

    def __init__(self, model: str | Path, *, provider: str = "cpu", long_side: int = 640,
                 confidence: float = 0.5, nms_threshold: float = 0.4,
                 session_factory: Callable[..., Any] | None = None):
        self.model = str(model); self.long_side = int(long_side); self.confidence = float(confidence)
        self.nms_threshold = float(nms_threshold)
        self.session = self._open_session(model, provider, session_factory)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        height, width = bgr_image.shape[:2]
        scale = self.long_side / max(height, width)
        resized = cv2.resize(bgr_image, (max(1, round(width * scale)), max(1, round(height * scale))))
        padded_h = math.ceil(resized.shape[0] / 32) * 32
        padded_w = math.ceil(resized.shape[1] / 32) * 32
        padded = np.zeros((padded_h, padded_w, 3), np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        inp = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = ((inp - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outputs = self.session.run(None, {self.input_name: inp})
        if len(outputs) != 9:
            raise ValueError(f"SCRFD requires 9 outputs, got {len(outputs)}")
        scores, boxes = outputs[:3], outputs[3:6]
        decoded: list[Box] = []
        for stride, score_head, box_head in zip(self.strides, scores, boxes):
            score_values = np.asarray(score_head).reshape(-1)
            score_values = score_values if np.all((score_values >= 0) & (score_values <= 1)) else _sigmoid(score_values)
            box_values = np.asarray(box_head).reshape(-1, 4)
            grid_w, grid_h = padded_w // stride, padded_h // stride
            expected = grid_w * grid_h * 2
            if len(score_values) != expected:
                raise ValueError(f"SCRFD stride {stride} output {len(score_values)} != {expected}")
            for index in np.flatnonzero(score_values >= self.confidence):
                cell = int(index) // 2
                iy, ix = divmod(cell, grid_w)
                cx, cy = ix * stride, iy * stride
                l, t, r, b = box_values[int(index)] * stride
                x1, y1, x2, y2 = (cx - l) / scale, (cy - t) / scale, (cx + r) / scale, (cy + b) / scale
                decoded.append(Box(round(x1), round(y1), round(x2), round(y2), float(score_values[int(index)])))
        return nms([box.clamp(width, height) for box in decoded], self.nms_threshold)


class YoloFaceDetector(_OnnxDetector):
    """Decoder for fixed 640 YOLO face exports and dynamic DFL exports."""
    def __init__(self, model: str | Path, *, provider: str = "cpu", long_side: int = 640, confidence: float = 0.5,
                 nms_threshold: float = 0.45, session_factory: Callable[..., Any] | None = None):
        self.model = str(model); self.long_side = int(long_side); self.confidence = float(confidence); self.nms_threshold = float(nms_threshold)
        self.dfl = "derronqi" in Path(model).name.lower()
        self.session = self._open_session(model, provider, session_factory)
        self.input_name = self.session.get_inputs()[0].name

    def _input(self, image: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = image.shape[:2]
        if self.dfl:
            scale = self.long_side / max(height, width)
            resized = cv2.resize(image, (round(width * scale), round(height * scale)))
            padded_h, padded_w = math.ceil(resized.shape[0] / 32) * 32, math.ceil(resized.shape[1] / 32) * 32
            canvas = np.full((padded_h, padded_w, 3), 114, np.uint8); canvas[:resized.shape[0], :resized.shape[1]] = resized
            return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0, scale, 0.0, 0.0
        scale = min(640 / width, 640 / height)
        rw, rh = round(width * scale), round(height * scale)
        resized = cv2.resize(image, (rw, rh)); canvas = np.full((640, 640, 3), 114, np.uint8)
        px, py = (640 - rw) // 2, (640 - rh) // 2; canvas[py:py + rh, px:px + rw] = resized
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0, scale, px, py

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        height, width = bgr_image.shape[:2]
        inp, scale, pad_x, pad_y = self._input(bgr_image)
        outputs = self.session.run(None, {self.input_name: inp})
        decoded: list[Box] = []
        if not self.dfl:
            output = np.asarray(outputs[0])[0].T
            scores = output[:, 4] if np.all((output[:, 4] >= 0) & (output[:, 4] <= 1)) else _sigmoid(output[:, 4])
            for index in np.flatnonzero(scores >= self.confidence):
                row = output[int(index)]
                score = float(scores[int(index)])
                cx, cy, w, h = row[:4]
                box = _restore_letterbox((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), width, height)
                decoded.append(Box(*(round(v) for v in box), score))
        else:
            for output, stride in zip(outputs, (8, 16, 32)):
                head = np.asarray(output)[0]
                if head.ndim != 3 or head.shape[0] != 80: raise ValueError("unexpected DFL YOLO head shape")
                _, grid_h, grid_w = head.shape
                head = head.transpose(1, 2, 0).reshape(-1, 80)
                scores = _sigmoid(head[:, 64])
                bins = np.arange(16, dtype=np.float32)
                logits = head[:, :64].reshape(-1, 4, 16)
                logits -= logits.max(axis=2, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=2, keepdims=True)
                dist = (probabilities * bins).sum(axis=2) * stride
                for index in np.flatnonzero(scores >= self.confidence):
                    iy, ix = divmod(int(index), grid_w); cx, cy = (ix + .5) * stride, (iy + .5) * stride
                    l, t, r, b = dist[int(index)]
                    box = ((cx-l) / scale, (cy-t) / scale, (cx+r) / scale, (cy+b) / scale)
                    decoded.append(Box(*(round(v) for v in box), float(scores[int(index)])))
        return nms([box.clamp(width, height) for box in decoded], self.nms_threshold)


class UltraFaceDetector(Detector):
    def __init__(self, model: str | Path, *, provider: str = "cpu", long_side: int = 640,
                 confidence: float = 0.5, session_factory: Callable[..., Any] | None = None):
        self.model = str(model)
        self.long_side = int(long_side)
        self.confidence = confidence
        self.fallback_reason = None
        if session_factory is None:
            import onnxruntime as ort
            session_factory = ort.InferenceSession
        requested = _providers(provider)
        try:
            self.session = session_factory(self.model, providers=requested)
            active = self.session.get_providers()
            self.provider = "dml" if "DmlExecutionProvider" in active and requested[0] == "DmlExecutionProvider" else "cpu"
        except Exception as exc:
            if requested[0] != "CPUExecutionProvider":
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self.session = session_factory(self.model, providers=["CPUExecutionProvider"])
                self.provider = "cpu"
            else:
                raise
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.model_h = int(shape[2]) if isinstance(shape[2], int) else 240
        self.model_w = int(shape[3]) if isinstance(shape[3], int) else 320

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        height, width = bgr_image.shape[:2]
        scale = self.long_side / max(height, width) if self.long_side else 1.0
        resized = cv2.resize(bgr_image, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale != 1 else bgr_image
        inp = cv2.resize(resized, (self.model_w, self.model_h))
        inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = (inp - 127.0) / 128.0
        outputs = self.session.run(None, {self.input_name: inp.transpose(2, 0, 1)[None]})
        score_out, box_out = outputs[0][0], outputs[1][0]
        boxes: list[Box] = []
        for score, coords in zip(score_out, box_out):
            confidence = float(score[1])
            if confidence < self.confidence:
                continue
            x1, y1, x2, y2 = coords[:4]
            # UltraFace exports normalized corner coordinates.
            if max(abs(float(v)) for v in coords[:4]) <= 2.0:
                x1, x2 = x1 * width, x2 * width
                y1, y2 = y1 * height, y2 * height
            else:
                x1, x2 = x1 / scale, x2 / scale
                y1, y2 = y1 / scale, y2 / scale
            boxes.append(Box(round(float(x1)), round(float(y1)), round(float(x2)), round(float(y2)), confidence))
        return nms(boxes)


class YuNetDetector(Detector):
    def __init__(self, model: str | Path, *, provider: str = "cpu", long_side: int = 640,
                 confidence: float = 0.6):
        if provider.lower() not in {"cpu", ""}:
            self.fallback_reason = "OpenCV FaceDetectorYN has no selectable DirectML provider"
        else:
            self.fallback_reason = None
        self.provider = "cpu"
        self.long_side = int(long_side)
        self.detector = cv2.FaceDetectorYN.create(str(model), "", (long_side, long_side), confidence, 0.3, 5000)

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        h, w = bgr_image.shape[:2]
        scale = self.long_side / max(h, w) if self.long_side else 1.0
        image = cv2.resize(bgr_image, (round(w * scale), round(h * scale))) if scale != 1 else bgr_image
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, result = self.detector.detect(image)
        if result is None:
            return []
        return [Box(round(row[0] / scale), round(row[1] / scale), round((row[0] + row[2]) / scale),
                    round((row[1] + row[3]) / scale), float(row[14])) for row in result]


class TiledDetector(Detector):
    def __init__(self, detector: Detector, *, tile_size: tuple[int, int] | None = None,
                 overlap: float = 0.2, nms_threshold: float = 0.1,
                 grid: tuple[int, int] | None = None):
        if tile_size is None and grid == (2, 2):
            tile_size = _TWO_BY_TWO_TILE_SIZE
        self.detector, self.tile_size, self.overlap, self.nms_threshold, self.grid = detector, tile_size, overlap, nms_threshold, grid
        self.provider = detector.provider
        self.fallback_reason = detector.fallback_reason

    def detect(self, bgr_image: np.ndarray) -> list[Box]:
        if not self.tile_size:
            return self.detector.detect(bgr_image)
        th, tw = self.tile_size
        h, w = bgr_image.shape[:2]
        if self.grid:
            rows, cols = self.grid
            y_positions = [round(i * max(0, h - th) / max(1, rows - 1)) for i in range(rows)]
            x_positions = [round(i * max(0, w - tw) / max(1, cols - 1)) for i in range(cols)]
        else:
            sx, sy = max(1, round(tw * (1 - self.overlap))), max(1, round(th * (1 - self.overlap)))
            y_positions = range(0, h, sy)
            x_positions = range(0, w, sx)
        all_boxes: list[Box] = []
        for y in y_positions:
            y0, y1 = min(y, max(0, h - th)), min(h, y + th)
            for x in x_positions:
                x0, x1 = min(x, max(0, w - tw)), min(w, x + tw)
                all_boxes.extend(restore_tile_boxes(self.detector.detect(bgr_image[y0:y1, x0:x1]), x0, y0, w, h))
        return nms(all_boxes, self.nms_threshold)


def create_detector(model: str | Path, *, provider: str = "cpu", long_side: int = 640,
                    confidence: float = 0.5, session_factory: Callable[..., Any] | None = None) -> Detector:
    name = Path(model).name.lower()
    if name.startswith("yunet"):
        return YuNetDetector(model, provider=provider, long_side=long_side, confidence=confidence)
    if name.startswith("scrfd"):
        return ScrfdDetector(model, provider=provider, long_side=long_side, confidence=confidence,
                             session_factory=session_factory)
    if name.startswith("yolov"):
        return YoloFaceDetector(model, provider=provider, long_side=long_side, confidence=confidence,
                                session_factory=session_factory)
    return UltraFaceDetector(model, provider=provider, long_side=long_side, confidence=confidence)
