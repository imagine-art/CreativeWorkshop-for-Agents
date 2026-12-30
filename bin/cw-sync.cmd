@echo off
setlocal
set "PYTHONUTF8=1"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY="
for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY set "PY=%%P"
if not defined PY (
  echo Python 3 is required to run cw-sync. >&2
  exit /b 1
)
"%PY%" -X utf8 "%ROOT%\tools\sync.py" %*
exit /b %ERRORLEVEL%
