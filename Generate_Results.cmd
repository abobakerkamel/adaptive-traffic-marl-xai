@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PROFILE=%~1"
if "%PROFILE%"=="" set "PROFILE=smoke"
set "W=%~2"
if "%W%"=="" set "W=1"
set "PY=runtime\python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ATv\Scripts\python.exe"
if not exist "%PY%" ( echo Run Setup_Full_Local.cmd first. & pause & exit /b 1 )
set "PYTHONPATH=%~dp0source\src"
echo Profile: %PROFILE%  (smoke = minutes, phase2 / final = hours; training is CPU, workers: 2nd argument, default 1)
"%PY%" -m traffic_rl doctor || ( pause & exit /b 1 )
"%PY%" -m traffic_rl benchmark --config "source\configs\%PROFILE%.toml" --workdir "data\%PROFILE%" --resume --workers %W% || ( pause & exit /b 1 )
"%PY%" -m traffic_rl build-demo --workdir "data\%PROFILE%" --out "demo\Traffic_Demo.html" || ( pause & exit /b 1 )
echo Finished. Run Start_Demo.cmd
pause
