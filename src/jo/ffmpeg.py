"""Locate the FFmpeg tools and classify video timing metadata."""

import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence


_ROOT = Path(__file__).resolve().parents[2]
# The window has no console, so without this every ffmpeg call opens one for a moment.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def resolve_tool(name: str) -> str:
    """Resolve a tool from its explicit override, PATH, or the bundled test tools."""
    override = os.environ.get(f"JO_{name.upper()}")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"{name} override does not exist: {override}")
    if getattr(sys, "frozen", False):  # the download carries its own copy, preferred over PATH
        beside = Path(sys.executable).parent / f"{name}.exe"
        if beside.is_file():
            return str(beside)
    found = shutil.which(name)
    if found:
        return found
    bundled = _ROOT / "work" / "bin" / f"{name}.exe"
    if bundled.is_file():
        return str(bundled)
    raise FileNotFoundError(f"could not find {name} on PATH or in {bundled.parent}")


def is_vfr(stream: Mapping[str, object], pts: Sequence[float] = ()) -> bool:
    """Return true when stream rates or observed frame PTS intervals are variable."""
    avg = str(stream.get("avg_frame_rate", "0/0"))
    rate = str(stream.get("r_frame_rate", "0/0"))
    try:
        if Fraction(avg) != Fraction(rate):
            return True
    except (ValueError, ZeroDivisionError):
        return True
    deltas = [round(b - a, 6) for a, b in zip(pts, pts[1:]) if b >= a]
    if len(deltas) < 2:
        return False
    return max(deltas) - min(deltas) > 1e-4
