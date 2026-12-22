@echo off
REM Start NoAcne (after running setup_windows.bat once). It appears in the system tray.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo NoAcne isn't set up yet. Double-click setup_windows.bat first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m noacne.main
