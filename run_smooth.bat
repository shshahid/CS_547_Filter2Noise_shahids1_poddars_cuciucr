@echo off
setlocal
call "%~dp0run_demo.cmd" smooth %*
set "RUN_EXIT=%ERRORLEVEL%"
pause
exit /b %RUN_EXIT%
