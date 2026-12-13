import subprocess

import pytest

from jo.frames import probe_frames
from jo.pipeline import PipelineError, run_pipeline


def _make_video(path, *, pix_fmt="yuv420p", rate="5", frames=7, audio=False):
    command = ["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate={rate}"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000"]
    command += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", pix_fmt]
    if audio:
        command += ["-c:a", "aac", "-shortest"]
    command += [str(path)]
    subprocess.run(command, check=True, capture_output=True)


def test_pipeline_encodes_odd_frame_count_and_normalizes_pts(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    _make_video(source, frames=7)

    result = run_pipeline(source, output, segment_frames=3, work_dir=tmp_path / "work")

    assert result.frame_count == 7
    frames = probe_frames(output)
    assert len(frames) == 7
    assert frames[0].pts == pytest.approx(0, abs=0.001)
    assert [frame.pts for frame in frames] == pytest.approx([i / 5 for i in range(7)], abs=0.001)


def test_pipeline_calls_frame_hook(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    _make_video(source, frames=2)
    seen = []

    def hook(index, frame):
        seen.append((index, frame.shape))
        return frame

    run_pipeline(source, output, segment_frames=3, process_frame=hook, work_dir=tmp_path / "work")
    assert seen == [(0, (48, 64, 3)), (1, (48, 64, 3))]


def test_pipeline_rejects_unsupported_pix_fmt_with_code_3(tmp_path):
    source = tmp_path / "10bit.mp4"
    _make_video(source, pix_fmt="yuv420p10le", frames=2)

    with pytest.raises(PipelineError) as error:
        run_pipeline(source, tmp_path / "output.mp4", work_dir=tmp_path / "work")
    assert error.value.code == 3


def test_pipeline_rejects_vfr_with_code_2(tmp_path):
    source = tmp_path / "source.mp4"
    regular = tmp_path / "regular.mp4"
    _make_video(regular, frames=6)
    subprocess.run([
        "ffmpeg", "-y", "-i", str(regular), "-vf",
        "setpts='N/(5*TB)+floor(N/3)/(10*TB)'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True, capture_output=True)

    with pytest.raises(PipelineError) as error:
        run_pipeline(source, tmp_path / "output.mp4", work_dir=tmp_path / "work")
    assert error.value.code == 2
