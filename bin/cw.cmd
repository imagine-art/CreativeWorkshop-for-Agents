@echo off
setlocal
set "PYTHONUTF8=1"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo CreativeWorkshop needs uv ^(https://docs.astral.sh/uv/^). Install it in PowerShell with: >&2
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" >&2
    exit /b 1
  )
  echo first run: preparing .venv ... >&2
  uv venv --quiet --python 3.12 "%ROOT%\.venv" || exit /b 1
  uv pip install --quiet --python "%PY%" -r "%ROOT%\assembly\requirements.txt" || exit /b 1
)
"%PY%" -X utf8 "%ROOT%\assembly\compose.py" %*
exit /b %ERRORLEVEL%
