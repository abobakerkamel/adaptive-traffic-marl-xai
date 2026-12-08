@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "demo\Traffic_Demo.html" goto real
echo No real results have been generated yet.
echo Opening the INTERFACE PREVIEW with synthetic FIXTURE data - these are not SUMO results.
echo Run Generate_Results.cmd to create the real demo.
start "" "%~dp0demo\Interface_Preview_FIXTURE.html"
goto end
:real
start "" "%~dp0demo\Traffic_Demo.html"
:end
timeout /t 4 >nul
exit /b 0
