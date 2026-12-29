@echo off
setlocal
set "PYTHONUTF8=1"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
rem Everything CreativeWorkshop fetches stays in this folder: uv, its cache, Python, every tool.
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%ROOT%\.cw\cache\uv"
if not defined UV_PYTHON_INSTALL_DIR set "UV_PYTHON_INSTALL_DIR=%ROOT%\.cw\python"
set "PATH=%ROOT%\.cw\bin;%PATH%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if exist "%PY%" (
  "%PY%" -I -c "import yaml" 2>nul
  if not errorlevel 1 goto run
)
where uv >nul 2>nul
if errorlevel 1 (
  echo fetching uv into .cw\bin ^(one small program, kept in this folder^) ... >&2
  if not exist "%ROOT%\.cw\bin" mkdir "%ROOT%\.cw\bin"
  set "UV_UNMANAGED_INSTALL=%ROOT%\.cw\bin"
  rem PowerShell 7 passes on its own modules, which the older PowerShell below cannot load.
  set "PSModulePath="
  powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" >&2
  set "UV_UNMANAGED_INSTALL="
  where uv >nul 2>nul
  if errorlevel 1 (
    echo could not fetch uv. Get it from https://docs.astral.sh/uv/ and try again. >&2
    exit /b 1
  )
)
echo preparing .venv ... >&2
rem After the folder is moved or its Python removed, .venv is still there but cannot start. Make it anew.
"%PY%" -I -c "" >nul 2>nul
if errorlevel 1 (
  uv venv --quiet --clear --python 3.12 "%ROOT%\.venv" || exit /b 1
)
uv pip install --quiet --python "%PY%" -r "%ROOT%\assembly\requirements.txt" || exit /b 1
:run
"%PY%" -X utf8 "%ROOT%\assembly\compose.py" %*
exit /b %ERRORLEVEL%
