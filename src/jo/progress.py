"""Progress lines for the window, and the remaining-time estimate made from them."""
import os
import time

from .applog import log

ENV = "JO_PROGRESS"  # set by the window; a command line run prints no progress lines
PREFIX = "@progress "
# Share of one video's processing time taken by each stage: (from, to), from a timed run of an 11 minute video.
# The rest after "render" is joining and checking the output. Fixed shares: a short video's second pass is
# cheaper than this, so its estimate runs long at first.
STAGES = {"detect": (0, .25), "gray": (.25, .29), "background": (.29, .32), "evidence": (.32, .55),
          "extend": (.55, .70), "render": (.70, .94)}

_stage, _printed = None, 0.0


def report(stage: str, done: float, total: float) -> None:
    global _stage, _printed
    changed = stage != _stage
    if changed:
        _stage = stage
        log.info("stage %s", stage)
    if not os.environ.get(ENV):
        return
    now = time.monotonic()
    if not changed and done < total and now - _printed < 1:
        return
    _printed = now
    first, last = STAGES[stage]
    part = min(1, max(0, done / total)) if total else 1
    print(f"{PREFIX}{stage} {first + (last - first) * part:.4f}", flush=True)


def remaining(since: float, start: float, now: float, fraction: float) -> float | None:
    """Seconds left, from the speed seen in this run only, so resumed and skipped work does not count."""
    gained = fraction - start
    if now - since < 30 or gained < .02:
        return None
    return (1 - fraction) * (now - since) / gained


def duration(seconds: float) -> str:
    hours, minutes = divmod(max(1, round(seconds / 60)), 60)
    return f"{hours}시간 {minutes}분" if hours else f"{minutes}분"
