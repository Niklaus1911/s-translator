@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ST_PY=%~dp0app\.venv\Scripts\python.exe"
if not exist "%ST_PY%" (
  echo Python environment missing. Run setup.cmd in the s-translator folder first. 1>&2
  exit /b 1
)
"%ST_PY%" -I -X utf8 "%~dp0app\runner.py" %*
exit /b %errorlevel%
