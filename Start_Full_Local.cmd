@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\Launch-Full.ps1"
if errorlevel 1 ( echo. & echo Launch failed. See START_HERE.md, or run Setup_Full_Local.cmd. & pause )
