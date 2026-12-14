"""Log files for finding out what happened: one per run, under %APPDATA%\\faceDetection\\logs."""
import logging
import os
import platform
import sys
import time
from pathlib import Path

from . import __version__

KEEP = 20  # newest files kept per kind
log = logging.getLogger("jo")
log.addHandler(logging.NullHandler())  # without start(), nothing is written or printed


def folder() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home()) / "faceDetection" / "logs"


def start(kind: str) -> Path | None:
    """Open a new log file. A log that cannot be written must not stop the program."""
    for previous in [h for h in log.handlers if isinstance(h, logging.FileHandler)]:
        log.removeHandler(previous)
        previous.close()
    try:
        root = folder()
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError:
        return None
    for old in sorted(root.glob(f"{kind}-*.log"), key=lambda p: p.name)[:-KEEP]:
        try:
            old.unlink()
        except OSError:  # open in an editor; it goes next time
            pass
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    # Not platform.platform(): it may run `cmd /c ver`, which flashes a window.
    system = "Windows build %d" % sys.getwindowsversion().build if sys.platform == "win32" else sys.platform
    log.info("faceDetection %s, %s, Python %s, %s logical CPUs", __version__, system,
             platform.python_version(), os.cpu_count())
    return path
