@echo off
REM NoAcne one-time setup for a new Windows 10/11 computer. Double-click to run.
REM Needs 64-bit Python 3.12-3.15 from python.org and an internet connection (about 400 MB).
setlocal
cd /d "%~dp0"
title NoAcne setup
echo.
echo  NoAcne setup
echo  ============
echo  This installs what NoAcne needs into a .venv folder here, downloads the
echo  hand and face models, and trains the starter model. It takes 5-15 minutes.
echo.

set "PY="
for %%v in (3.14 3.15 3.13 3.12) do (
  if not defined PY py -%%v -c "import sys" >nul 2>nul && set "PY=py -%%v"
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] and sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo  Python was not found.
  echo  Install 64-bit Python 3.14 from https://www.python.org/downloads/windows/
  echo  and tick "Add python.exe to PATH", then double-click this file again.
  echo.
  pause
  exit /b 1
)
echo  Using: %PY%

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo  [1/5] Creating the environment...
  %PY% -m venv .venv || goto fail
) else (
  echo.
  echo  [1/5] Environment already exists.
)
set "VPY=.venv\Scripts\python.exe"

echo.
echo  [2/5] Installing packages (the longest step)...
"%VPY%" -m pip install --disable-pip-version-check -q --upgrade pip || goto fail
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt || goto fail

echo.
echo  [3/5] Downloading the hand, face and pose models...
"%VPY%" scripts\get_models.py || goto fail

echo.
echo  [4/5] Training the starter model (1-3 minutes)...
"%VPY%" -m noacne.train --synthetic-only --fast || goto fail

echo.
echo  [5/5] Checking that everything works...
"%VPY%" -m noacne.main --selftest || goto fail

powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\NoAcne.lnk'); $s.TargetPath='%~dp0start_noacne.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0noacne\assets\icon.ico'; $s.WindowStyle=7; $s.Save()" >nul 2>nul && echo  Added a NoAcne shortcut to your desktop.

echo.
echo  Setup finished. Starting NoAcne...
echo  Next time, double-click start_noacne.bat (or the desktop shortcut).
start "" ".venv\Scripts\pythonw.exe" -m noacne.main
timeout /t 5 >nul
exit /b 0

:fail
echo.
echo  Setup stopped because of the error above.
echo  - "DLL load failed": turn off Smart App Control (Windows Security, App ^& browser control), then run setup again.
echo  - Network errors: check your internet connection and run setup again.
echo  Running setup again is safe; it continues where it left off.
echo.
pause
exit /b 1
