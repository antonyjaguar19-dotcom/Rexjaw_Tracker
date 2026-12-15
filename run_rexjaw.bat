@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto notready
".venv\Scripts\python.exe" -m rexjaw %*
if not "%ERRORLEVEL%"=="0" goto stopped
exit /b 0

:notready
echo RexJaw Tracker is not set up in this folder yet.
echo Run setup_rexjaw.bat once, then start this file again.
pause
exit /b 1

:stopped
set CODE=%ERRORLEVEL%
echo.
echo RexJaw Tracker stopped with an error (code %CODE%).
echo Start it again to recover your work. The log files are in
if defined REXJAW_CONFIG_DIR (echo   %REXJAW_CONFIG_DIR%\logs) else (echo   %APPDATA%\RexJawTracker\logs)
pause
exit /b %CODE%
