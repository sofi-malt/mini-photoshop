from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


BLEND_MODES = ("Normal", "Multiply", "Screen", "Overlay")


@dataclass
class Layer:
    name: str
    image: np.ndarray
    visible: bool = True
    opacity: float = 1.0
    locked: bool = False
    blend_mode: str = "Normal"


class LayerStack:
    """Manages an ordered stack of image layers with blend modes, lock, and compositing."""

    def __init__(self):
        self.layers: List[Layer] = []
        self.active_index: int = -1

    @staticmethod
    def _normalize_bgr(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image[:, :, :3].copy()

    def set_background(self, image: np.ndarray) -> None:
        if image is None:
            raise ValueError("Background image cannot be None.")
        bgr = self._normalize_bgr(image)
        self.layers = [Layer(name="Background", image=bgr, visible=True, opacity=1.0)]
        self.active_index = 0

    def add_layer(
        self,
        name: str,
        image: np.ndarray,
        opacity: float = 1.0,
        blend_mode: str = "Normal",
    ) -> int:
        if image is None:
            raise ValueError("Layer image cannot be None.")
        if blend_mode not in BLEND_MODES:
            raise ValueError(f"Unsupported blend mode '{blend_mode}'.")
        bgr = self._normalize_bgr(image)
        self.layers.append(
            Layer(
                name=name,
                image=bgr,
                visible=True,
                opacity=float(np.clip(opacity, 0.0, 1.0)),
                blend_mode=blend_mode,
            )
        )
        self.active_index = len(self.layers) - 1
        return self.active_index

    def update_layer_image(self, index: int, image: np.ndarray) -> None:
        """Replace pixel content of a specific unlocked layer without destroying other layers."""
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        if image is None:
            raise ValueError("Layer image cannot be None.")
        if self.layers[index].locked:
            raise ValueError(f"Layer '{self.layers[index].name}' is locked.")
        self.layers[index].image = self._normalize_bgr(image)

    def duplicate_layer(self, index: int) -> int:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        src = self.layers[index]
        copy_layer = Layer(
            name=f"{src.name} Copy",
            image=src.image.copy(),
            visible=src.visible,
            opacity=src.opacity,
            locked=False,
            blend_mode=src.blend_mode,
        )
        self.layers.insert(index + 1, copy_layer)
        self.active_index = index + 1
        return self.active_index

    def rename_layer(self, index: int, new_name: str) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        if self.layers[index].locked:
            raise ValueError(f"Layer '{self.layers[index].name}' is locked.")
        if not new_name.strip():
            raise ValueError("Layer name cannot be empty.")
        self.layers[index].name = new_name.strip()

    def set_locked(self, index: int, locked: bool) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        self.layers[index].locked = bool(locked)

    def set_blend_mode(self, index: int, mode: str) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        if mode not in BLEND_MODES:
            raise ValueError(f"Unsupported blend mode '{mode}'.")
        if self.layers[index].locked:
            raise ValueError(f"Layer '{self.layers[index].name}' is locked.")
        self.layers[index].blend_mode = mode

    def remove_layer(self, index: int) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        if len(self.layers) == 1:
            raise ValueError("Cannot remove the only remaining layer.")
        if self.layers[index].locked:
            raise ValueError("Cannot remove a locked layer.")
        self.layers.pop(index)
        self.active_index = min(self.active_index, len(self.layers) - 1)

    def set_visibility(self, index: int, visible: bool) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        self.layers[index].visible = bool(visible)

    def set_opacity(self, index: int, opacity: float) -> None:
        if not 0 <= index < len(self.layers):
            raise IndexError("Layer index out of range.")
        if self.layers[index].locked:
            raise ValueError(f"Layer '{self.layers[index].name}' is locked.")
        self.layers[index].opacity = float(np.clip(opacity, 0.0, 1.0))

    def move_up(self, index: int) -> None:
        if 0 <= index < len(self.layers) - 1:
            self.layers[index], self.layers[index + 1] = (
                self.layers[index + 1],
                self.layers[index],
            )
            self.active_index = index + 1

    def move_down(self, index: int) -> None:
        if 0 < index < len(self.layers):
            self.layers[index], self.layers[index - 1] = (
                self.layers[index - 1],
                self.layers[index],
            )
            self.active_index = index - 1

    def snapshot(self) -> Tuple[List[Layer], int]:
        """Return a deep copy of all layers and active index for Undo/Redo."""
        copied = [
            Layer(
                name=l.name,
                image=l.image.copy(),
                visible=l.visible,
                opacity=l.opacity,
                locked=l.locked,
                blend_mode=l.blend_mode,
            )
            for l in self.layers
        ]
        return copied, self.active_index

    def restore_snapshot(self, snap: Tuple[List[Layer], int]) -> None:
        layers_list, active_idx = snap
        self.layers = [
            Layer(
                name=l.name,
                image=l.image.copy(),
                visible=l.visible,
                opacity=l.opacity,
                locked=l.locked,
                blend_mode=l.blend_mode,
            )
            for l in layers_list
        ]
        self.active_index = max(-1, min(len(self.layers) - 1, active_idx))

    @staticmethod
    def _blend(base: np.ndarray, top: np.ndarray, mode: str) -> np.ndarray:
        b = base / 255.0
        t = top / 255.0
        if mode == "Multiply":
            res = b * t
        elif mode == "Screen":
            res = 1.0 - (1.0 - b) * (1.0 - t)
        elif mode == "Overlay":
            res = np.where(b < 0.5, 2.0 * b * t, 1.0 - 2.0 * (1.0 - b) * (1.0 - t))
        else:
            res = t
        return np.clip(res * 255.0, 0, 255)

    def composite(self) -> Optional[np.ndarray]:
        if not self.layers:
            return None
        h, w = self.layers[0].image.shape[:2]
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        for layer in self.layers:
            if not layer.visible or layer.opacity <= 0.0:
                continue
            img = layer.image
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            blended = self._blend(canvas, img.astype(np.float32), layer.blend_mode)
            alpha = layer.opacity
            canvas = canvas * (1.0 - alpha) + blended * alpha
        return np.clip(canvas, 0, 255).astype(np.uint8)
