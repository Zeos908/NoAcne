import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Never touch the real user config/data directories from tests."""
    monkeypatch.setenv("NOACNE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("NOACNE_DATA_DIR", str(tmp_path / "data"))
    yield
