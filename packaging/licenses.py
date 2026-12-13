"""Copy the licence files of what the exe carries into <app>/licenses. Usage: python packaging/licenses.py <dist/faceDetection>"""
import shutil
import sys
import sysconfig
from pathlib import Path

app = Path(sys.argv[1])
site = Path(sysconfig.get_paths()["purelib"])
target = app / "licenses"
target.mkdir(exist_ok=True)

for name in ("numpy", "opencv_python", "onnxruntime_directml", "protobuf", "flatbuffers", "packaging", "coloredlogs",
             "humanfriendly", "sympy", "mpmath"):
    for info in site.glob(f"{name}-*.dist-info"):
        for file in info.rglob("*"):
            if file.is_file() and any(word in file.name.upper() for word in ("LICENSE", "COPYING", "NOTICE", "METADATA")):
                shutil.copy2(file, target / f"{name}-{file.name}")
for pattern in ("cv2/LICENSE*", "onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"):
    for file in site.glob(pattern):
        shutil.copy2(file, target / f"{file.parent.name}-{file.name}")
for file in Path(sys.base_prefix).glob("LICENSE*"):
    shutil.copy2(file, target / f"python-{file.name}")
for file in Path(sys.base_prefix).glob("Library/lib/tk8.6/license.terms"):
    shutil.copy2(file, target / "tk-license.terms")
print(len(list(target.iterdir())), "licence files in", target)
