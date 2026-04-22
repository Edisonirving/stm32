@echo off
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" (
  echo Bundled Python not found: %PYTHON%
  exit /b 1
)
"%PYTHON%" "%~dp0download_air_negatives.py" %*
