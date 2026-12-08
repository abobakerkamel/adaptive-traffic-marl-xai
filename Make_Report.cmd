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
"%PY%" -m traffic_rl report --phase 3 --workdir "data\%PROFILE%" --out "data\%PROFILE%\report_phase3" || ( pause & exit /b 1 )
echo.
echo Report written to data\%PROFILE%\report_phase3.md  (a .pdf is written too when the PDF export is available)
pause
