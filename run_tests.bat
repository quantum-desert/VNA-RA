@echo off
rem Runs the test-suite (creates the venv and installs dependencies if needed).
rem Extra arguments are passed to pytest, e.g.  run_tests.bat -k controller
setlocal
call "%~dp0vna.bat" test %*
set "RESULT=%errorlevel%"
rem Keep the window open when the script was double-clicked in Explorer.
echo %cmdcmdline% | find /i "%~nx0" >nul
if not errorlevel 1 pause
exit /b %RESULT%
