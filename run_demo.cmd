@echo off
setlocal
cd /d "%~dp0"
set "DEMO_PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" set "DEMO_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined DEMO_PYTHON if exist "%USERPROFILE%\.conda\envs\filter2noise-cpu\python.exe" set "DEMO_PYTHON=%USERPROFILE%\.conda\envs\filter2noise-cpu\python.exe"
for %%D in ("%USERPROFILE%\miniforge3" "C:\Miniforge3" "%USERPROFILE%\miniconda3" "C:\Miniconda3" "%USERPROFILE%\anaconda3" "C:\ProgramData\anaconda3") do if not defined DEMO_PYTHON if exist "%%~D\envs\filter2noise-cpu\python.exe" set "DEMO_PYTHON=%%~D\envs\filter2noise-cpu\python.exe"
if not defined DEMO_PYTHON if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "DEMO_PYTHON=%CONDA_PREFIX%\python.exe"
if not defined DEMO_PYTHON (
    echo Python environment not found. Follow docs\how_to_run.txt first.
    echo Expected .venv or the Conda environment filter2noise-cpu.
    exit /b 1
)
echo Using "%DEMO_PYTHON%"
"%DEMO_PYTHON%" "%~dp0compare_smooth_sigmas.py" demo --variant %*
exit /b %ERRORLEVEL%
