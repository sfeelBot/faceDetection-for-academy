# Installs this folder's program, replacing an older one. Only the files the program ships are removed;
# models\ and anything else in the install folder is left alone.
param([string]$Target, [switch]$Yes)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms

$source = $PSScriptRoot
# Fixed names, so that versions installed before this script existed are covered too. _internal goes first.
$items = '_internal', 'faceDetection.exe', 'ffmpeg.exe', 'ffprobe.exe', 'licenses', 'install.cmd', 'install.ps1'

function Show-Note([string]$text) {
    if ($Yes) { Write-Output $text } else { [void][Windows.Forms.MessageBox]::Show($text, 'faceDetection 설치') }
}
function Stop-Install([string]$text) { Show-Note $text; exit 1 }
function Test-Installed([string]$folder) {
    (Test-Path -LiteralPath "$folder\faceDetection.exe") -and (Test-Path -LiteralPath "$folder\_internal")
}
function Rename-Whole([string]$from, [string]$to) {
    # A plain rename: it either happens completely or not at all (Move-Item may copy half a folder).
    if (Test-Path -LiteralPath $from -PathType Container) { [IO.Directory]::Move($from, $to) }
    else { [IO.File]::Move($from, $to) }
}

$remember = Join-Path $env:APPDATA 'faceDetection\install.txt'
if (-not (Test-Installed $source)) { Stop-Install '압축을 모두 푼 폴더에서 install.cmd 를 실행하세요.' }

if (-not $Target) {
    $dialog = New-Object Windows.Forms.FolderBrowserDialog
    $dialog.Description = '이전 버전이 있으면 그 폴더를 고르세요. 처음이면 설치할 폴더를 고르세요.'
    $default = Join-Path $env:LOCALAPPDATA 'Programs\faceDetection'
    if (Test-Path -LiteralPath $remember) { $default = (Get-Content -LiteralPath $remember -Encoding UTF8 -TotalCount 1) }
    if (Test-Installed $default) { $dialog.SelectedPath = $default }
    if ($dialog.ShowDialog() -ne 'OK') { exit 1 }
    $Target = $dialog.SelectedPath
}
$Target = [IO.Path]::GetFullPath($Target).TrimEnd('\')
# A folder with other things in it is not taken over: the program gets its own folder inside.
if ((Test-Path -LiteralPath $Target) -and -not (Test-Installed $Target) -and (Get-ChildItem -LiteralPath $Target -Force)) {
    $Target = Join-Path $Target 'faceDetection'
}
$update = Test-Installed $Target
if (-not $update -and (Test-Path -LiteralPath $Target) -and (Get-ChildItem -LiteralPath $Target -Force |
        Where-Object Name -ne 'models')) {
    Stop-Install "이 폴더에는 다른 파일이 있습니다. 다른 폴더를 고르세요.`n$Target"
}

$a = "$($source.TrimEnd('\'))\"; $b = "$Target\"
if ($a.StartsWith($b, 'OrdinalIgnoreCase') -or $b.StartsWith($a, 'OrdinalIgnoreCase')) {
    Stop-Install "압축을 푼 폴더와 설치 폴더가 겹칩니다. 다른 곳에 압축을 풀고 실행하세요.`n$Target"
}
if (Get-Process faceDetection, ffmpeg, ffprobe -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.StartsWith($b, 'OrdinalIgnoreCase') }) {
    Stop-Install '프로그램이 실행 중입니다. 닫은 뒤 다시 설치하세요.'
}

if (-not $Yes) {
    $question = if ($update) { "이전 버전의 프로그램 파일을 지우고 새로 설치합니다.`n모델(models)과 다른 파일은 그대로 둡니다." }
                else { '새로 설치합니다.' }
    if ([Windows.Forms.MessageBox]::Show("$question`n`n$Target", 'faceDetection 설치', 'OKCancel') -ne 'OK') { exit 1 }
}

New-Item -ItemType Directory -Force -Path $Target, "$Target\models" | Out-Null
$aside = Join-Path $Target ".old-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $aside | Out-Null
$moved = @(); $copied = @()
try {
    foreach ($item in $items) {
        if (Test-Path -LiteralPath "$Target\$item") {
            Rename-Whole "$Target\$item" "$aside\$item"
            $moved += $item
        }
    }
    foreach ($item in $items) {
        if (Test-Path -LiteralPath "$source\$item") {
            $copied += $item
            Copy-Item -LiteralPath "$source\$item" -Destination "$Target\$item" -Recurse
        }
    }
    Get-ChildItem -LiteralPath "$source\models" -Filter '*.txt' -ErrorAction SilentlyContinue |
        Copy-Item -Destination "$Target\models" -Force
} catch {
    $reason = $_.Exception.Message
    foreach ($item in $copied) { Remove-Item -LiteralPath "$Target\$item" -Recurse -Force -ErrorAction SilentlyContinue }
    foreach ($item in $moved) { Rename-Whole "$aside\$item" "$Target\$item" }
    Remove-Item -LiteralPath $aside -Recurse -Force -ErrorAction SilentlyContinue
    Stop-Install "설치하지 못해 이전 상태로 두었습니다. 프로그램과 탐색기 창을 닫고 다시 하세요.`n$reason"
}
Remove-Item -LiteralPath $aside -Recurse -Force -ErrorAction SilentlyContinue

try {
    New-Item -ItemType Directory -Force -Path (Split-Path $remember) | Out-Null
    Set-Content -LiteralPath $remember -Value $Target -Encoding UTF8
} catch { }  # only saves a click next time
$next = if (Test-Path -LiteralPath "$Target\models\scrfd_500m.onnx") { '' }
        else { "`n`n모델 파일을 models 폴더에 scrfd_500m.onnx 이름으로 넣으세요." }
Show-Note "설치했습니다.`n$Target\faceDetection.exe$next"
if (-not $Yes) { Start-Process explorer.exe "`"$Target`"" }
