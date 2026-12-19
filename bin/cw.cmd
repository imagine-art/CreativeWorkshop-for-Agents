@echo off
setlocal
set "PYTHONUTF8=1"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if exist "%PY%" (
  "%PY%" -I -c "import yaml" 2>nul
  if not errorlevel 1 goto run
)
where uv >nul 2>nul
if errorlevel 1 (
  echo CreativeWorkshop needs uv ^(https://docs.astral.sh/uv/^). Install it in PowerShell with: >&2
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" >&2
  exit /b 1
)
echo preparing .venv ... >&2
if not exist "%PY%" (
  uv venv --quiet --python 3.12 "%ROOT%\.venv" || exit /b 1
)
uv pip install --quiet --python "%PY%" -r "%ROOT%\assembly\requirements.txt" || exit /b 1
:run
"%PY%" -X utf8 "%ROOT%\assembly\compose.py" %*
exit /b %ERRORLEVEL%
