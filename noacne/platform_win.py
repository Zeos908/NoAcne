"""Windows-only helpers: active app name (opt-in) and start-with-Windows.

Everything degrades to a no-op on other platforms or when pywin32 is missing.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)
IS_WINDOWS = sys.platform == "win32"


def active_app_name() -> str | None:
    """Executable name of the foreground app, e.g. 'chrome.exe'. Never the
    window title. None when unavailable."""
    if not IS_WINDOWS:
        return None
    try:
        import psutil
        import win32gui
        import win32process
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return None
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return psutil.Process(pid).name()
    except Exception:
        return None


def _startup_dir() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


SHORTCUT_NAME = "NoAcne.lnk"


def _launch_target() -> tuple[str, str, str]:
    """(target, arguments, working dir) that starts the tray app."""
    if getattr(sys, "frozen", False):  # PyInstaller build
        exe = Path(sys.executable)
        return str(exe), "", str(exe.parent)
    pyw = Path(sys.executable).with_name("pythonw.exe")
    py = str(pyw if pyw.exists() else sys.executable)
    root = Path(__file__).resolve().parent.parent
    return py, "-m noacne.main", str(root)


def set_start_with_windows(enabled: bool) -> bool:
    """Add/remove a shortcut in the user's Startup folder. Returns success."""
    if not IS_WINDOWS:
        return False
    link = _startup_dir() / SHORTCUT_NAME
    if not enabled:
        try:
            link.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    target, args, cwd = _launch_target()

    def q(s: str) -> str:
        return s.replace("'", "''")

    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{}');"
          "$s.TargetPath='{}';$s.Arguments='{}';$s.WorkingDirectory='{}';$s.Save()").format(
        q(str(link)), q(target), q(args), q(cwd))
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       check=True, capture_output=True, timeout=20,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return link.exists()
    except Exception as e:
        log.warning("could not create startup shortcut: %s", e)
        return False


def start_with_windows_enabled() -> bool:
    return IS_WINDOWS and (_startup_dir() / SHORTCUT_NAME).exists()
