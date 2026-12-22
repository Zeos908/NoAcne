@echo off
REM Build the Windows app into dist\NoAcne\NoAcne.exe  (run from a venv with requirements-dev.txt installed)
setlocal
python scripts\get_models.py || exit /b 1
if not exist models\behavior_clf.joblib (
  echo No trained model found: training the bootstrap model...
  python -m noacne.train --synthetic --fast || exit /b 1
)
pyinstaller noacne.spec --noconfirm --clean || exit /b 1
dist\NoAcne\NoAcne.exe --selftest
echo.
echo Built dist\NoAcne\NoAcne.exe  (zip the whole dist\NoAcne folder to share it)
