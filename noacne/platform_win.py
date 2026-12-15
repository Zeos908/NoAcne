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


# --------------------------------------------------------------- camera names
# OpenCV's DirectShow backend numbers cameras in the order DirectShow lists
# them, so the n-th name here is "camera index n" in NoAcne (open_camera tries
# DirectShow first). Plain ctypes COM calls: no extra dependency.

def camera_names() -> list[str]:
    """Friendly names of the video capture devices, e.g. ["Integrated Webcam",
    "Logitech C920"], in camera-index order. [] when unknown (not Windows, or
    the lookup failed); callers then fall back to "Camera 0", "Camera 1", ..."""
    if not IS_WINDOWS:
        return []
    try:
        return _dshow_video_device_names()
    except Exception:
        log.warning("could not list camera names", exc_info=True)
        return []


def _dshow_video_device_names(limit: int = 16) -> list[str]:
    import ctypes
    import uuid
    from ctypes import POINTER, byref, c_long, c_ulong, c_ushort, c_void_p, c_wchar_p

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", c_ulong), ("Data2", c_ushort), ("Data3", c_ushort),
                    ("Data4", ctypes.c_ubyte * 8)]

    class VARIANT(ctypes.Structure):  # 24 bytes on x64, 16 on x86
        _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                    ("val", c_void_p), ("pad", c_void_p)]

    def guid(s: str) -> GUID:
        return GUID.from_buffer_copy(uuid.UUID(s).bytes_le)

    CLSID_SystemDeviceEnum = guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
    IID_ICreateDevEnum = guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
    CLSID_VideoInputDeviceCategory = guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")
    IID_IPropertyBag = guid("55272A00-42CB-11CE-8135-00AA004BB851")
    VT_BSTR = 8

    def call(obj: c_void_p, index: int, argtypes: list, *args) -> int:
        """Call method `index` of a COM object's vtable; returns the HRESULT."""
        vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        proto = ctypes.WINFUNCTYPE(c_long, c_void_p, *argtypes)
        return proto(vtbl[index])(obj, *args)

    def release(obj: c_void_p) -> None:
        if obj:
            call(obj, 2, [])  # IUnknown::Release

    # Private handles, so setting argtypes can't affect other code using ctypes.windll.
    ole32 = ctypes.WinDLL("ole32")
    oleaut32 = ctypes.WinDLL("oleaut32")
    ole32.CoInitializeEx.argtypes = [c_void_p, ctypes.c_uint]
    ole32.CoInitializeEx.restype = c_long
    ole32.CoCreateInstance.argtypes = [POINTER(GUID), c_void_p, ctypes.c_uint, POINTER(GUID),
                                       POINTER(c_void_p)]
    ole32.CoCreateInstance.restype = c_long
    oleaut32.VariantClear.argtypes = [POINTER(VARIANT)]

    # S_OK or S_FALSE (already initialized) must be balanced by CoUninitialize;
    # RPC_E_CHANGED_MODE means COM is already up in another mode, which is fine.
    hr = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    uninit = hr in (0, 1)
    names: list[str] = []
    try:
        devenum = c_void_p()
        if ole32.CoCreateInstance(byref(CLSID_SystemDeviceEnum), None, 0x1,  # CLSCTX_INPROC_SERVER
                                  byref(IID_ICreateDevEnum), byref(devenum)) != 0:
            return []
        try:
            enum = c_void_p()
            # ICreateDevEnum::CreateClassEnumerator; S_FALSE + NULL = no cameras
            hr = call(devenum, 3, [POINTER(GUID), POINTER(c_void_p), c_ulong],
                      byref(CLSID_VideoInputDeviceCategory), byref(enum), 0)
            if hr != 0 or not enum:
                return []
            try:
                while len(names) < limit:
                    mon, fetched = c_void_p(), c_ulong()
                    # IEnumMoniker::Next
                    hr = call(enum, 3, [c_ulong, POINTER(c_void_p), POINTER(c_ulong)],
                              1, byref(mon), byref(fetched))
                    if hr != 0 or fetched.value == 0 or not mon:
                        break
                    try:
                        bag = c_void_p()
                        # IMoniker::BindToStorage(NULL, NULL, IID_IPropertyBag, &bag)
                        hr = call(mon, 9, [c_void_p, c_void_p, POINTER(GUID), POINTER(c_void_p)],
                                  None, None, byref(IID_IPropertyBag), byref(bag))
                        name = ""
                        if hr == 0 and bag:
                            try:
                                var = VARIANT()
                                # IPropertyBag::Read("FriendlyName", &var, NULL)
                                if call(bag, 3, [c_wchar_p, POINTER(VARIANT), c_void_p],
                                        "FriendlyName", byref(var), None) == 0:
                                    if var.vt == VT_BSTR and var.val:
                                        name = ctypes.wstring_at(var.val)
                                    oleaut32.VariantClear(byref(var))
                            finally:
                                release(bag)
                        names.append(name.strip())
                    finally:
                        release(mon)
            finally:
                release(enum)
        finally:
            release(devenum)
    finally:
        if uninit:
            ole32.CoUninitialize()
    return names


def camera_labels(names: list[str]) -> list[str]:
    """Display labels for camera_names(): blank names become "Camera n" and
    identical names get a number, e.g. two "USB Camera" -> "USB Camera (2)"."""
    labels, seen = [], {}
    for i, name in enumerate(names):
        base = name or f"Camera {i}"
        seen[base] = seen.get(base, 0) + 1
        labels.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return labels
