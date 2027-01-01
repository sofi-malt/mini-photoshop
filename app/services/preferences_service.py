import json
import os
from typing import Any, Dict

from app.utils.paths import get_user_data_dir


DEFAULT_PREFERENCES_PATH = os.path.join(get_user_data_dir(), "user_preferences.json")

DEFAULT_PREFERENCES: Dict[str, Any] = {
    "theme": "dark",
    "recent_files": [],
    "show_grid": False,
    "grid_size": 32,
    "show_rulers": False,
    "show_guides": True,
    "brush_size": 16,
    "brush_hardness": 0.8,
    "primary_color": [255, 140, 40],      # BGR
    "secondary_color": [255, 255, 255],   # BGR
    "default_jpeg_quality": 95,
    "autosave_enabled": True,
    "autosave_interval_sec": 60,
    "confirm_destructive": True,
}


def load_preferences(path: str = DEFAULT_PREFERENCES_PATH) -> Dict[str, Any]:
    """Load persisted user preferences, falling back to safe defaults."""
    prefs = dict(DEFAULT_PREFERENCES)
    prefs["recent_files"] = []
    prefs["primary_color"] = list(DEFAULT_PREFERENCES["primary_color"])
    prefs["secondary_color"] = list(DEFAULT_PREFERENCES["secondary_color"])
    if not os.path.isfile(path):
        return prefs
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            for key in DEFAULT_PREFERENCES:
                if key in data:
                    prefs[key] = data[key]
    except Exception:
        pass
    return prefs


def save_preferences(prefs: Dict[str, Any], path: str = DEFAULT_PREFERENCES_PATH) -> str:
    """Persist user preferences to disk."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(prefs, handle, indent=2)
    return path


def add_recent_file(
    prefs: Dict[str, Any],
    file_path: str,
    path: str = DEFAULT_PREFERENCES_PATH,
    limit: int = 15,
) -> Dict[str, Any]:
    """Record a recently opened image path at the top of preferences['recent_files']."""
    norm = os.path.normpath(file_path)
    recents = [p for p in prefs.get("recent_files", []) if os.path.normpath(p) != norm]
    recents.insert(0, norm)
    prefs["recent_files"] = recents[:limit]
    save_preferences(prefs, path)
    return prefs
