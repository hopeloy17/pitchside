@echo off
setlocal
title Pitchside setup
cd /d "%~dp0"
echo.
echo   Setting up Pitchside...
echo.

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY goto :nopython
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul || goto :nopython

if not exist ".venv\Scripts\python.exe" (
    echo   Creating a private Python environment in the .venv folder...
    %PY% -m venv .venv || goto :failed
)

echo   Installing what Pitchside needs. The first time this takes a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check || goto :failed

echo.
echo   Adding Pitchside to your Desktop and Start menu...
".venv\Scripts\python.exe" -m pitchside.shortcuts || goto :failed

echo.
echo   All done! Open Pitchside from your Desktop or the Start menu.
echo.
choice /c YN /m "  Open Pitchside now"
if errorlevel 2 goto :end
start "" ".venv\Scripts\pythonw.exe" -m pitchside.gui
goto :end

:nopython
echo   Pitchside needs Python 3.10 or newer, and it wasn't found.
echo   Install it from https://www.python.org/downloads/
echo   and tick "Add python.exe to PATH" in the installer. Then run this again.
goto :end

:failed
echo.
echo   Something went wrong. The messages above say what.

:end
echo.
pause
