import os
import sys


def resource_path(relative_path: str) -> str:
    """Resolve bundled read-only asset paths safely for source and PyInstaller."""
    if hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        # Project root (two levels above app/utils/paths.py)
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base_path, relative_path)


def get_user_data_dir() -> str:
    """Return a writable directory for user preferences, recent files, and autosave.

    Uses %APPDATA%\\MiniPhotoShop when running as a frozen PyInstaller .exe
    so the app works even when installed in a read-only folder like Program Files.
    Uses local 'exports/' when running from source.
    """
    if getattr(sys, "frozen", False):
        appdata = os.getenv("APPDATA") or os.path.expanduser("~")
        path = os.path.join(appdata, "MiniPhotoShop")
        os.makedirs(path, exist_ok=True)
        return path
    return "exports"
