@echo off
setlocal
pushd "%~dp0" || exit /b 1
uv run --locked python -m tools.start
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
