# PyInstaller spec for NoAcne. Build with:  pyinstaller noacne.spec --noconfirm
# One-folder build (not one-file): starts faster and trips antivirus less.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH)
models = root / "models"
needed = ["hand_landmarker.task", "face_landmarker.task", "pose_landmarker_lite.task"]
missing = [m for m in needed if not (models / m).exists()]
if missing:
    raise SystemExit(f"missing {missing}: run `python scripts/get_models.py` first")
if not (models / "behavior_clf.joblib").exists():
    print("WARNING: models/behavior_clf.joblib not found; the build will use heuristic rules. "
          "Run `python -m noacne.train` first.")

datas = [(str(p), "models") for p in models.glob("*") if p.suffix in (".task", ".joblib", ".npz", ".json")]
datas += [(str(root / "noacne" / "assets"), "noacne/assets")]
datas += collect_data_files("mediapipe")
binaries = collect_dynamic_libs("mediapipe")

a = Analysis(
    ["run_noacne.py"],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["sklearn.ensemble._hist_gradient_boosting", "sklearn.utils._typedefs",
                   "PySide6.QtMultimedia", "win32gui", "win32process", "psutil"],
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="NoAcne",
    icon=str(root / "noacne" / "assets" / "icon.ico"),
    console=False,  # tray app: no console window
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="NoAcne", upx=False)
