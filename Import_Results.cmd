@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "ZIPFILE=%~1"
if "%ZIPFILE%"=="" ( echo Usage: Import_Results.cmd Results_final.zip   ^(or drag the zip file onto this script^) & pause & exit /b 1 )
set "PY=runtime\python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ATv\Scripts\python.exe"
if not exist "%PY%" ( echo Run Setup_Full_Local.cmd first. & pause & exit /b 1 )
set "PYTHONPATH=%~dp0source\src"
"%PY%" -m traffic_rl import-results --zip "%ZIPFILE%" --build-demo || ( pause & exit /b 1 )
echo.
echo Done. Open the demo with Start_Demo.cmd
pause
