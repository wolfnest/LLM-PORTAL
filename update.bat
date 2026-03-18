@echo off
cd /d %~dp0
echo Pulling latest from GitHub...
git pull origin main
echo.
echo Updated.
pause
