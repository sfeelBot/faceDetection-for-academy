import json
import subprocess

import cv2
import pytest

from jo.ffmpeg import is_vfr, resolve_tool
from jo.frames import assert_unique_images, extract_frame, probe_frames, write_index


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / "synthetic.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5",
        "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ], check=True, capture_output=True)
    return path


def test_probe_pts_and_extract_frame(video, tmp_path):
    frames = probe_frames(video)
    assert len(frames) == 5
    assert [f.index for f in frames] == list(range(5))
    assert frames[0].pts == pytest.approx(0.0)
    output = extract_frame(video, 2, tmp_path / "frame.png", frames=frames)
    image = cv2.imread(str(output), cv2.IMREAD_COLOR)
    assert output.exists() and output.stat().st_size > 0
    assert image.shape == (48, 64, 3)


def test_index_json_records_pts_and_paths(video, tmp_path):
    frames = probe_frames(video)
    output = write_index(video, frames, tmp_path / "index.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["frames"][2]["pts"] == pytest.approx(frames[2].pts)


def test_missing_k_and_empty_file_fail(video, tmp_path):
    with pytest.raises(IndexError):
        extract_frame(video, 99, tmp_path / "missing.png", frames=probe_frames(video))
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError):
        probe_frames(empty)


def test_vfr_like_input_has_pts_list(video, tmp_path):
    vfr = tmp_path / "vfr.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video), "-vf", "setpts='N/(5*TB)+floor(N/3)/(10*TB)'",
        "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vfr),
    ], check=True, capture_output=True)
    frames = probe_frames(vfr)
    assert len(frames) >= 2
    assert all(frames[i].pts <= frames[i + 1].pts for i in range(len(frames) - 1))


def test_vfr_probe_classification_uses_pts_intervals():
    assert is_vfr({"avg_frame_rate": "5/1", "r_frame_rate": "5/1"}, [0.0, 0.2, 0.4, 0.8])


def test_tool_override_is_used(monkeypatch, tmp_path):
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"tool")
    monkeypatch.setenv("JO_FFMPEG", str(ffmpeg))
    assert resolve_tool("ffmpeg") == str(ffmpeg)


def test_distinct_k_duplicate_images_are_rejected(tmp_path):
    first, second = tmp_path / "k-1.png", tmp_path / "k-9.png"
    first.write_bytes(b"same pixels")
    second.write_bytes(b"same pixels")
    with pytest.raises(RuntimeError, match="duplicate"):
        assert_unique_images([first, second])


def test_successful_ffmpeg_without_output_fails(video, tmp_path, monkeypatch):
    frames = probe_frames(video)

    class SuccessfulWithoutOutput:
        returncode = 0
        stderr = ""

    monkeypatch.setattr("jo.frames.subprocess.run", lambda *args, **kwargs: SuccessfulWithoutOutput())
    with pytest.raises(RuntimeError, match="extraction failed"):
        extract_frame(video, 0, tmp_path / "missing.png", frames=frames)
