import multiprocessing
import os
import sys


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()  # a frozen exe starts its detection workers through here
    argv = sys.argv[1:] if argv is None else argv
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None:  # windowed exe without a pipe
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        elif hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if not argv:
        from .gui import run

        return run()
    from .cli import main as cli

    return cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
