@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto missing
start "Talkatoo" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0talkatoo.py"
exit /b 0

:missing
echo Talkatoo needs its local environment. See README.md for setup.
pause
exit /b 1
