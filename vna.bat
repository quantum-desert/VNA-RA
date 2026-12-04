@echo off
rem ===========================================================================
rem  VNA-RA launcher
rem
rem    vna.bat               start the GUI (no console window; log in logs\vna_ra.log)
rem    vna.bat sim           start the GUI with the built-in instrument simulator
rem    vna.bat console       start the GUI attached to this console (shows the log live)
rem    vna.bat test [args]   run the test-suite (extra args are passed to pytest)
rem    vna.bat setup         only create the venv / install dependencies
rem    vna.bat zurich-setup  also install the LabOne API (requirements-zurich.txt)
rem                          needed only for the Zurich UHF tab on real hardware
rem
rem  On first use a virtual environment is created in .venv and the packages in
rem  requirements.txt (and requirements-dev.txt for tests) are installed. They are
rem  re-installed automatically whenever a requirements file changes.
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

rem ---- create the virtual environment if needed -------------------------------
if exist "%VENV_PY%" goto :have_venv
call :find_python
if errorlevel 1 goto :fail
echo Creating virtual environment in .venv using %BASE_PY% ...
%BASE_PY% -m venv "%VENV_DIR%"
if errorlevel 1 goto :fail
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail
:have_venv

rem ---- install / update dependencies ------------------------------------------
call :ensure_requirements requirements.txt
if errorlevel 1 goto :fail
if /i "%~1"=="test" (
    call :ensure_requirements requirements-dev.txt
    if errorlevel 1 goto :fail
)
if /i "%~1"=="zurich-setup" (
    call :ensure_requirements requirements-zurich.txt
    if errorlevel 1 goto :fail
)

rem ---- dispatch ---------------------------------------------------------------
if /i "%~1"=="setup" goto :do_setup
if /i "%~1"=="zurich-setup" goto :do_setup
if /i "%~1"=="test" goto :do_test
if /i "%~1"=="sim" goto :do_sim
if /i "%~1"=="console" goto :do_console
if /i "%~1"=="--help" goto :do_console_all
if /i "%~1"=="-h" goto :do_console_all
if /i "%~1"=="--version" goto :do_console_all
rem pythonw: no console window, just the app (with its own taskbar icon).
start "" "%VENV_DIR%\Scripts\pythonw.exe" -m vna_ra %*
exit /b 0

:do_console_all
"%VENV_PY%" -m vna_ra %*
exit /b %errorlevel%

:do_console
"%VENV_PY%" -m vna_ra %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:do_setup
echo Environment is ready.
exit /b 0

:do_test
"%VENV_PY%" -m pytest %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:do_sim
start "" "%VENV_DIR%\Scripts\pythonw.exe" -m vna_ra --simulate %2 %3 %4 %5 %6 %7 %8 %9
exit /b 0


rem ===========================================================================
rem  :ensure_requirements <file>
rem    pip-installs <file> unless an identical copy was installed before.
rem ===========================================================================
:ensure_requirements
set "REQ_FILE=%~1"
set "STAMP=%VENV_DIR%\.installed-%~n1.txt"
fc /b "%REQ_FILE%" "%STAMP%" >nul 2>&1
if not errorlevel 1 exit /b 0
echo Installing dependencies from %REQ_FILE% ...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 exit /b 1
copy /y "%REQ_FILE%" "%STAMP%" >nul
exit /b 0


rem ===========================================================================
rem  :find_python
rem    Sets BASE_PY to a Python 3.10+ interpreter (py launcher preferred).
rem ===========================================================================
:find_python
set "BASE_PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=py -3"
    exit /b 0
)
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=python"
    exit /b 0
)
echo ERROR: Python 3.10 or newer was not found.
echo        Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
exit /b 1


:fail
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
