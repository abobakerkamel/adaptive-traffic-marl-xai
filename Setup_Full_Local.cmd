@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo One-time setup: creates a SHORT-path environment in %LOCALAPPDATA%\ATv and installs Python packages (needs internet ONCE).
echo SUMO binaries come from the "eclipse-sumo" pip package. Python 3.11+ must already be installed.
where py >nul 2>nul && (set "PYBOOT=py -3") || (set "PYBOOT=python")
set "VENV=%LOCALAPPDATA%\ATv"
if exist "runtime\venv" echo Old runtime\venv found: you can delete that folder.
if not exist "%VENV%\Scripts\python.exe" ( %PYBOOT% -m venv "%VENV%" || goto :fail )
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
"%VENV%\Scripts\python.exe" -m pip install -r "source\requirements.txt" || goto :fail
set "PYTHONPATH=%~dp0source\src"
"%VENV%\Scripts\python.exe" -m traffic_rl doctor
echo Done. Next: Start_Full_Local.cmd  or  Generate_Results.cmd smoke
pause & exit /b 0
:fail
echo Setup failed. Check the messages above.
pause & exit /b 1
