@echo off
setlocal
call "%~dp0run_demo.cmd" all %*
set "RUN_EXIT=%ERRORLEVEL%"
pause
exit /b %RUN_EXIT%
