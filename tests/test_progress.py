"""Progress lines, the remaining-time estimate, and the log files."""
import ast
import logging
from pathlib import Path

import pytest

from jo import applog, progress


def test_estimate_uses_only_the_speed_of_this_run():
    assert progress.remaining(0, .70, 29, .80) is None  # too early
    assert progress.remaining(0, .70, 60, .71) is None  # too little done
    assert progress.remaining(0, .70, 100, .80) == pytest.approx(200)  # resumed at 70%: not 25 s
    assert progress.duration(20) == "1분" and progress.duration(5400) == "1시간 30분"


def test_progress_lines_are_printed_only_for_the_window(monkeypatch, capsys):
    monkeypatch.delenv(progress.ENV, raising=False)
    progress.report("detect", 1, 2)
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(progress.ENV, "1")
    progress.report("render", 50, 100)
    assert capsys.readouterr().out == "@progress render 0.7700\n"


def test_a_log_file_records_the_traceback_and_old_files_are_dropped(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(applog, "KEEP", 2)
    applog.folder().mkdir(parents=True)
    for number in range(3):
        (applog.folder() / f"run-20000101-00000{number}-1.log").write_text("old")
    path = applog.start("run")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        applog.log.exception("failed lesson.mp4")
    text = path.read_text(encoding="utf-8")
    for handler in [h for h in applog.log.handlers if isinstance(h, logging.FileHandler)]:
        applog.log.removeHandler(handler)
        handler.close()
    assert "logical CPUs" in text and "failed lesson.mp4" in text and "RuntimeError: boom" in text
    assert len(list(applog.folder().glob("run-*.log"))) == 2


def test_every_program_started_hides_its_console_window():
    """The window has no console: a call without creationflags flashes one on the user's screen."""
    missing = []
    for path in (Path(applog.__file__).parent).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"
                    and node.func.attr in ("run", "Popen", "call", "check_call", "check_output")
                    and not any(k.arg == "creationflags" for k in node.keywords)):
                missing.append(f"{path.name}:{node.lineno}")
    assert missing == []
