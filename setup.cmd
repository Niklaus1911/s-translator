@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Bootstrap only: use the inbox PowerShell/ZipFile, not a downloaded script.
rem No activation, admin rights, or change of PowerShell execution policy.
set "ST_APP=%~dp0app"
set "ST_UV=%ST_APP%\.tools\uv.exe"
set "ST_UV_SHA256=1791d7a9ed5b6df13ccf80f102e025c333010d96326b4ff0262aa3b578835c5a"
set "ST_PY=%ST_APP%\.venv\Scripts\python.exe"
set "UV_PROJECT_ENVIRONMENT=%ST_APP%\.venv"
set "PYTHONUTF8=1"
if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /I not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo This installer needs Windows on an x64 PC. 1>&2
  exit /b 1
)
rem One PyTorch is installed: CPU, or CUDA when chosen now (--backend=cuda) or by an earlier run that verified it.
set "ST_TORCH=windows-cpu"
if exist "%ST_APP%\.tools\cuda.json" set "ST_TORCH=windows-cuda"
rem SHIFT does not change %%* below. Check mode never downloads uv or Python.
rem cmd splits --backend=cuda at the =, unless the argument came quoted.
:scan
if "%~1"=="" goto install
if /I "%~1"=="--backend" set "ST_TORCH=windows-%~2"
if /I "%~1"=="--backend=cpu" set "ST_TORCH=windows-cpu"
if /I "%~1"=="--backend=directml" set "ST_TORCH=windows-cpu"
if /I "%~1"=="--backend=cuda" set "ST_TORCH=windows-cuda"
if /I "%~1"=="--check" goto run
if /I "%~1"=="--help" goto usage
if /I "%~1"=="-h" goto usage
shift
goto scan

:install
rem DirectML runs beside the CPU PyTorch. Any other word is refused by setup_windows.py.
if /I not "%ST_TORCH%"=="windows-cuda" set "ST_TORCH=windows-cpu"
rem pwsh 7 can pass a module path that hides Windows PowerShell's built-in cmdlets.
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue';" ^
  "$uv=$env:ST_UV; $sha=$env:ST_UV_SHA256;" ^
  "if ((Test-Path -LiteralPath $uv) -and (Get-FileHash -LiteralPath $uv -Algorithm SHA256).Hash -eq $sha) { exit 0 };" ^
  "$dir=Join-Path ([IO.Path]::GetDirectoryName($uv)) ([guid]::NewGuid().ToString());" ^
  "[void][IO.Directory]::CreateDirectory($dir); try {" ^
  "Write-Host 'Downloading uv 0.13.7 for Windows x64'; $zip=Join-Path $dir 'uv.zip';" ^
  "Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip;" ^
  "if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021') { throw 'uv archive checksum mismatch' };" ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::ExtractToDirectory($zip,$dir);" ^
  "$exe=Join-Path $dir 'uv.exe'; if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $sha) { throw 'uv.exe checksum mismatch' };" ^
  "[IO.File]::Copy($exe,$uv,$true) } finally { Remove-Item -Recurse -Force -LiteralPath $dir }"
if errorlevel 1 exit /b 1
if exist "%UV_PROJECT_ENVIRONMENT%" (
  "%ST_UV%" run --isolated --managed-python --python 3.12 --no-project --no-config -- python -I -S -X utf8 -B "%ST_APP%\setup_windows.py" --prepare-environment
  if errorlevel 1 exit /b 1
)
"%ST_UV%" sync --directory "%ST_APP%" --python 3.12 --managed-python --frozen --inexact --no-default-groups --group %ST_TORCH%
if errorlevel 1 exit /b 1

:run
if not exist "%ST_PY%" (
  echo Python environment missing. Run setup.cmd without --check first. 1>&2
  exit /b 1
)
"%ST_PY%" -I -X utf8 -B "%ST_APP%\setup_windows.py" %*
exit /b %errorlevel%

:usage
echo Usage: setup.cmd [--check] [--verify] [--models=base,quality,offline,fonts]
echo                  [--backend=cpu^|cuda^|directml] [--adapter=N] [--test-page]
echo Default: install all four groups. Use --models=none for the runtime only.
echo CPU by default. Use an NVIDIA card for everything and test it on a public page, with no API:
echo   setup.cmd --backend=cuda --test-page
echo Or AMD, for the glyph segmentation only:
echo   setup.cmd --models=base --backend=directml --test-page
echo --check makes no downloads. --verify also re-hashes existing model files.
exit /b 0
