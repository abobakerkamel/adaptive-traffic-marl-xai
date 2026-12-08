@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PROFILE=%~1"
if "%PROFILE%"=="" set "PROFILE=final"
set "PY=runtime\python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ATv\Scripts\python.exe"
if not exist "%PY%" ( echo Run Setup_Full_Local.cmd first. & pause & exit /b 1 )
set "PYTHONPATH=%~dp0source\src"
echo Packing data\%PROFILE% into ONE zip file next to this script...
"%PY%" -m traffic_rl pack-results --workdir "data\%PROFILE%" --out "Results_%PROFILE%.zip" || ( pause & exit /b 1 )
pause
