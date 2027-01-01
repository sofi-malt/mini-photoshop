import base64
import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.services.history_manager import HistoryManager
from app.services.layer_manager import Layer, LayerStack
from app.utils.paths import get_user_data_dir


PROJECT_FORMAT_VERSION = 2


def _encode_image(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode layer image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_image(data_b64: str) -> np.ndarray:
    raw = base64.b64decode(data_b64.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode layer image from .mps project.")
    return img


def save_project(
    file_path: str,
    layer_stack: LayerStack,
    metadata: Optional[Dict[str, Any]] = None,
    history_manager: Optional[HistoryManager] = None,
) -> str:
    """Safely save a .mps project using atomic replacement and backup."""
    if not file_path.lower().endswith(".mps"):
        file_path += ".mps"
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload: Dict[str, Any] = {
        "version": PROJECT_FORMAT_VERSION,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "metadata": dict(metadata or {}),
        "active_index": layer_stack.active_index,
        "layers": [
            {
                "name": layer.name,
                "visible": layer.visible,
                "opacity": layer.opacity,
                "locked": layer.locked,
                "blend_mode": layer.blend_mode,
                "image_png_b64": _encode_image(layer.image),
            }
            for layer in layer_stack.layers
        ],
    }

    if history_manager is not None:
        payload["history"] = history_manager.get_history_summary()

    tmp_path = f"{file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    if os.path.isfile(file_path):
        shutil.copy2(file_path, f"{file_path}.bak")

    os.replace(tmp_path, file_path)
    return file_path


def load_project(file_path: str) -> Tuple[LayerStack, Dict[str, Any]]:
    """Load and validate a .mps project, returning (LayerStack, metadata)."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Project file not found: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Corrupted project file '{file_path}': {exc}") from exc

    if not isinstance(payload, dict) or "layers" not in payload or "version" not in payload:
        raise ValueError("Invalid .mps project structure.")

    stack = LayerStack()
    stack.layers = [
        Layer(
            name=item["name"],
            image=_decode_image(item["image_png_b64"]),
            visible=bool(item.get("visible", True)),
            opacity=float(item.get("opacity", 1.0)),
            locked=bool(item.get("locked", False)),
            blend_mode=str(item.get("blend_mode", "Normal")),
        )
        for item in payload["layers"]
    ]
    stack.active_index = int(payload.get("active_index", 0 if stack.layers else -1))

    meta = dict(payload.get("metadata", {}))
    meta["version"] = payload["version"]
    meta["saved_at"] = payload.get("saved_at")
    if "history" in payload:
        meta["history"] = payload["history"]
    return stack, meta


def save_recovery(
    layer_stack: LayerStack,
    metadata: Optional[Dict[str, Any]] = None,
    recovery_dir: Optional[str] = None,
) -> str:
    """Save autosave recovery data separately from the main project."""
    target_dir = recovery_dir or get_user_data_dir()
    os.makedirs(target_dir, exist_ok=True)
    rec_path = os.path.join(target_dir, "autosave_recovery.mps")
    return save_project(rec_path, layer_stack, metadata)


def load_recovery(recovery_dir: Optional[str] = None) -> Optional[Tuple[LayerStack, Dict[str, Any]]]:
    target_dir = recovery_dir or get_user_data_dir()
    rec_path = os.path.join(target_dir, "autosave_recovery.mps")
    if not os.path.isfile(rec_path):
        return None
    return load_project(rec_path)


def clear_recovery(recovery_dir: Optional[str] = None) -> None:
    target_dir = recovery_dir or get_user_data_dir()
    rec_path = os.path.join(target_dir, "autosave_recovery.mps")
    if os.path.isfile(rec_path):
        os.remove(rec_path)


def record_recent_project(
    file_path: str, registry_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Record a project in the recent projects JSON registry."""
    reg_path = registry_path or os.path.join(get_user_data_dir(), "recent_projects.json")
    parent = os.path.dirname(reg_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    entries = get_recent_projects(reg_path)
    entries = [e for e in entries if e.get("path") != file_path]
    now = datetime.now(timezone.utc).isoformat()
    mtime = (
        datetime.fromtimestamp(os.path.getmtime(file_path), tz=timezone.utc).isoformat()
        if os.path.isfile(file_path)
        else now
    )
    entries.insert(
        0,
        {
            "name": os.path.basename(file_path),
            "path": file_path,
            "last_opened": now,
            "last_modified": mtime,
        },
    )
    entries = entries[:15]
    with open(reg_path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=2)
    return entries


def get_recent_projects(registry_path: Optional[str] = None) -> List[Dict[str, Any]]:
    reg_path = registry_path or os.path.join(get_user_data_dir(), "recent_projects.json")
    if not os.path.isfile(reg_path):
        return []
    try:
        with open(reg_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def remove_recent_project(
    file_path: str, registry_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    reg_path = registry_path or os.path.join(get_user_data_dir(), "recent_projects.json")
    entries = [e for e in get_recent_projects(reg_path) if e.get("path") != file_path]
    parent = os.path.dirname(reg_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(reg_path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=2)
    return entries
