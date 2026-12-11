@echo off
REM Windows launcher: sets up Python 3.11 + a virtual environment (first time only) and starts
REM the pipeline. Run it again after any interruption: finished steps are skipped.
setlocal EnableExtensions
cd /d "%~dp0.."
set "ROOT=%CD%\"
set "PYDIR=%ROOT%tools\py311"
set "VENV=%ROOT%.venv"
set "PY=%VENV%\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul 2>&1
if not exist "%ROOT%work" mkdir "%ROOT%work"
set "SETUPLOG=%ROOT%work\setup_log.txt"

echo.
echo ===== Setup check =====

where nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_driver

if exist "%PY%" goto :have_venv

set "BASEPY="
if exist "%PYDIR%\python.exe" set "BASEPY=%PYDIR%\python.exe"
if defined BASEPY goto :make_venv
py -3.11 -c "import sys" >nul 2>&1
if errorlevel 1 goto :install_python
for /f "delims=" %%i in ('py -3.11 -c "import sys;print(sys.executable)"') do set "BASEPY=%%i"
if defined BASEPY goto :make_venv

:install_python
echo Downloading Python 3.11.9 ...
if not exist "%ROOT%tools" mkdir "%ROOT%tools"
curl -L --retry 5 -o "%ROOT%tools\python-3.11.9-amd64.exe" https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
if errorlevel 1 goto :fail
echo Installing Python 3.11.9 into %PYDIR% ...
"%ROOT%tools\python-3.11.9-amd64.exe" /quiet InstallAllUsers=0 TargetDir="%PYDIR%" Include_launcher=0 Include_test=0 PrependPath=0 Shortcuts=0 AssociateFiles=0
if errorlevel 1 goto :fail
set "BASEPY=%PYDIR%\python.exe"
if not exist "%BASEPY%" goto :fail

:make_venv
echo Creating virtual environment with "%BASEPY%" ...
"%BASEPY%" -m venv "%VENV%"
if errorlevel 1 goto :fail

:have_venv
if exist "%VENV%\.deps_ok_v3" goto :run
echo Installing packages (first time only, about 10 minutes) ...
"%PY%" -m pip install --upgrade "pip==24.3.1" >> "%SETUPLOG%" 2>&1
"%PY%" -m pip install "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128 >> "%SETUPLOG%" 2>&1
if errorlevel 1 goto :fail_pip
"%PY%" -m pip install -r "%ROOT%requirements.txt" >> "%SETUPLOG%" 2>&1
if errorlevel 1 goto :fail_pip
"%PY%" -c "import torch,sys; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'GPUs', torch.cuda.device_count()); sys.exit(0 if ok else 1)"
if errorlevel 1 goto :no_cuda
echo ok> "%VENV%\.deps_ok_v3"

:run
echo.
echo ===== Starting the pipeline =====
"%PY%" "%ROOT%run.py" %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo ===== FINISHED. Results are in work\results =====
) else if "%RC%"=="10" (
  echo ===== STAGE 1 FINISHED: generator screening done. Run CONTINUE.bat for stage 2. =====
) else (
  echo ===== The pipeline stopped with code %RC%. Read the last ERROR lines above. =====
  echo ===== After fixing the problem, run RUN.bat again: it continues where it stopped. =====
)
pause
exit /b %RC%

:no_driver
echo [ERROR] nvidia-smi was not found. Install the NVIDIA driver first, then run RUN.bat again.
pause
exit /b 1

:no_cuda
echo [ERROR] PyTorch was installed but cannot see the GPUs. Update the NVIDIA driver to version 570 or newer.
pause
exit /b 1

:fail_pip
echo [ERROR] Package installation failed. Details are in %SETUPLOG%
echo Check the internet connection, then run RUN.bat again.
pause
exit /b 1

:fail
echo [ERROR] Setup failed. Check the internet connection, then run RUN.bat again.
pause
exit /b 1
