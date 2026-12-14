"""The update script replaces the shipped files and nothing else."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "packaging" / "install.ps1"
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows installer")


def program(folder: Path, version: str, extra=()):
    for name in ("faceDetection.exe", "_internal/core.dll", "licenses/a.txt", *extra):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{version} {name}")
    return folder


def install(source: Path, target: Path):
    (source / "install.ps1").write_bytes(SCRIPT.read_bytes())
    return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(source / "install.ps1"),
                           "-Target", str(target), "-Yes"], capture_output=True, timeout=60)


def tree(folder: Path):
    return {p.relative_to(folder).as_posix(): p.read_text() for p in folder.rglob("*")
            if p.is_file() and p.name != "install.ps1"}


def test_update_replaces_program_files_and_keeps_what_the_user_put_there(tmp_path):
    old = program(tmp_path / "old [app]", "v1", ("_internal/gone.dll", "ffmpeg.exe", "models/scrfd_500m.onnx",
                                                   "output/lesson.mp4", "note.txt"))
    new = program(tmp_path / "new", "v2", ("ffmpeg.exe", "models/put scrfd_500m.onnx here.txt"))
    assert install(new, old).returncode == 0
    files = tree(old)
    assert files["faceDetection.exe"] == "v2 faceDetection.exe" and files["_internal/core.dll"].startswith("v2")
    assert str(old) in (Path(os.environ["APPDATA"]) / "faceDetection" / "install.txt").read_text(encoding="utf-8-sig")
    assert "_internal/gone.dll" not in files and not list(old.glob(".old-*"))
    assert files["models/scrfd_500m.onnx"] == "v1 models/scrfd_500m.onnx"
    assert files["output/lesson.mp4"] == "v1 output/lesson.mp4" and files["note.txt"] == "v1 note.txt"


def test_a_file_in_use_leaves_the_old_version_as_it_was(tmp_path):
    old = program(tmp_path / "old", "v1", ("models/scrfd_500m.onnx",))
    new = program(tmp_path / "new", "v2")
    before = tree(old)
    with (old / "faceDetection.exe").open("rb"):  # Windows refuses to rename an open file
        assert install(new, old).returncode == 1
    assert tree(old) == before and not list(old.glob(".old-*"))


def test_a_folder_with_other_files_gets_a_subfolder(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "keep.txt").write_text("mine")
    assert install(program(tmp_path / "new", "v2"), documents).returncode == 0
    assert (documents / "faceDetection" / "faceDetection.exe").is_file()
    assert (documents / "keep.txt").read_text() == "mine"


def test_the_unzipped_folder_is_never_the_install_folder(tmp_path):
    new = program(tmp_path / "new", "v2")
    before = tree(new)
    assert install(new, new).returncode == 1
    assert tree(new) == before
