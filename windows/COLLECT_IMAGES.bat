@echo off
REM Collects only the synthetic images of a finished run into ZIP files (read-only).
cd /d "%~dp0.."
".venv\Scripts\python.exe" scripts\collect_images.py %*
explorer "work\export"
pause
