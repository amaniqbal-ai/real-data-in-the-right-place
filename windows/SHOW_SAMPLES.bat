@echo off
REM PDF with generated images of every screened model. Safe while the experiment runs (CPU only).
cd /d "%~dp0.."
".venv\Scripts\python.exe" run.py --samples
echo PDF: work\results\samples_stage1\Generated_Samples_Report.pdf
pause
