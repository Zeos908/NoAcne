@echo off
REM Build the Windows app into dist\Aware\Aware.exe  (run from a venv with requirements-dev.txt installed)
setlocal
python scripts\get_models.py || exit /b 1
if not exist models\behavior_clf.joblib (
  echo No trained model found: training the bootstrap model...
  python -m aware.train --synthetic || exit /b 1
)
pyinstaller aware.spec --noconfirm --clean || exit /b 1
dist\Aware\Aware.exe --selftest
echo.
echo Built dist\Aware\Aware.exe  (zip the whole dist\Aware folder to share it)
