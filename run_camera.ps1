$python = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (-not (Test-Path $python)) {
    throw "Bundled Python not found: $python"
}

& $python (Join-Path $PSScriptRoot "webcam_realtime.py") @args
