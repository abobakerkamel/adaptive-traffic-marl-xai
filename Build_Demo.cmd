@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PROFILE=%~1"
if "%PROFILE%"=="" ( echo Usage: Build_Demo.cmd profile   e.g. Build_Demo.cmd ppocheck & pause & exit /b 1 )
set "PY=runtime\python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ATv\Scripts\python.exe"
if not exist "%PY%" ( echo Run Setup_Full_Local.cmd first. & pause & exit /b 1 )
set "PYTHONPATH=%~dp0source\src"
"%PY%" -m traffic_rl build-demo --workdir "data\%PROFILE%" --out "demo\Traffic_Demo.html" || ( pause & exit /b 1 )
echo Demo rebuilt from data\%PROFILE% (no re-evaluation). Run Start_Demo.cmd
pause
