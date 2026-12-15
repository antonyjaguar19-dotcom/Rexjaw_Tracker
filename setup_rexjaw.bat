@echo off
rem Sets RexJaw Tracker up in this folder: a Python environment of its own (.venv),
rem the packages RexJaw needs and its C++ core. It can be run again at any time,
rem for example after an update.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto packages
set "PY="
py -3.11 -c "pass" >nul 2>nul && set "PY=py -3.11"
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >nul 2>nul && set "PY=python"
if not defined PY goto nopython
echo [1/4] Making the Python environment (.venv) ...
%PY% -m venv .venv
if errorlevel 1 goto failed

:packages
echo [2/4] Installing the packages ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed

echo [3/4] Building the C++ core ...
set CORE=yes
".venv\Scripts\python.exe" tools\build_core.py
if errorlevel 1 set CORE=no

echo [4/4] Checking ...
".venv\Scripts\python.exe" -c "import rexjaw.app; from rexjaw.core.diagnostics import system_report; print(system_report())"
if errorlevel 1 goto failed
echo.
if "%CORE%"=="yes" goto ready
echo RexJaw Tracker works, but WITHOUT its C++ core: tracking, lenses and solving
echo are much slower. To build the core, install "Visual Studio Build Tools" with
echo "Desktop development with C++" (visualstudio.microsoft.com/downloads) and run
echo this file again.
pause
exit /b 2

:ready
echo RexJaw Tracker is ready. Start it with run_rexjaw.bat
pause
exit /b 0

:nopython
echo RexJaw Tracker needs Python 3.11 (64 bit). Install it from python.org/downloads
echo and run this file again.
pause
exit /b 1

:failed
echo.
echo The setup did not finish. The lines above say why.
pause
exit /b 1
