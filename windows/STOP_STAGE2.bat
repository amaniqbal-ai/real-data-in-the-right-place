@echo off
REM Stops the running experiment and cancels stage 2. Finished work is kept.
cd /d "%~dp0.."
choice /M "Stop the running experiment now"
if errorlevel 2 exit /b 0
".venv\Scripts\python.exe" run.py --stop-stage2
pause
