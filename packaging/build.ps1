# Builds dist\faceDetection\faceDetection.exe (PyInstaller onedir). The model is never bundled; -FFmpeg <gyan build folder> adds FFmpeg.
# Usage: packaging\build.ps1 -OutDir <folder>   (after: pip install -r requirements-build.txt)
param([Parameter(Mandatory)][string]$OutDir, [string]$Python, [string]$FFmpeg)
$ErrorActionPreference = 'Continue'  # PyInstaller logs to stderr; the exit code decides
$root = Split-Path $PSScriptRoot
if (-not $Python) { $Python = "$root\.venv\Scripts\python.exe" }
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
# A conda Python keeps Tcl/Tk and friends in Library\bin, which PyInstaller only finds through PATH.
$base = & $Python -c "import sys; print(sys.base_prefix)"
if (Test-Path "$base\Library\bin") { $env:PATH = "$base\Library\bin;$env:PATH" }
& $Python -m PyInstaller --noconfirm --clean --onedir --windowed --name faceDetection `
    --collect-all onnxruntime --paths "$root\src" `
    --icon "$root\src\jo\icon.ico" --add-data "$root\src\jo\icon.ico;jo" `
    --distpath "$OutDir\dist" --workpath "$OutDir\build" --specpath $OutDir "$root\packaging\entry.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force "$OutDir\dist\faceDetection\models" | Out-Null

$app = Join-Path $OutDir "dist\faceDetection"
Set-Content -Encoding UTF8 (Join-Path $app "models\put scrfd_500m.onnx here.txt") "See README or the manual: https://github.com/sfeelBot/faceDetection-for-academy#readme"
Copy-Item "$PSScriptRoot\install.cmd", "$PSScriptRoot\install.ps1" $app
if ($FFmpeg) {  # a gyan.dev build folder: bin\, LICENSE, README.txt
    Copy-Item "$FFmpeg\bin\ffmpeg.exe", "$FFmpeg\bin\ffprobe.exe" $app
    New-Item -ItemType Directory -Force (Join-Path $app "licenses\ffmpeg") | Out-Null
    Copy-Item "$FFmpeg\LICENSE", "$FFmpeg\README.txt" (Join-Path $app "licenses\ffmpeg")
}
