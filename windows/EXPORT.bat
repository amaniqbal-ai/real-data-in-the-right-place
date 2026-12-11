@echo off
REM Builds work\export\PAPER_RESULTS_<date>.zip and FULL_RELEASE_<date>.zip from a finished run.
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Run windows\RUN.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run.py --export
explorer "work\export"
pause
