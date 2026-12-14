import os
import tempfile
from pathlib import Path


_temp_root = (Path(__file__).parents[1] / "work" / "pt" / "pytest-run").resolve()
_temp_root.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_temp_root)
os.environ["APPDATA"] = str(_temp_root / "appdata")  # logs and settings stay out of the real profile
