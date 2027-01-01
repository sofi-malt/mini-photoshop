from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class HistoryEntry:
    operation: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    image: Optional[np.ndarray] = None
    layers_snapshot: Any = None


class HistoryManager:
    """Manages image processing history with undo, redo, and step restore."""

    def __init__(self):
        self._original: Optional[np.ndarray] = None
        self._entries: List[HistoryEntry] = []
        self._index: int = -1

    def set_original(self, image: np.ndarray, layers_snapshot: Any = None) -> None:
        if image is None:
            raise ValueError("Original image cannot be None.")
        self._original = image.copy()
        self._entries = [
            HistoryEntry(
                operation="Original Image",
                parameters={},
                image=image.copy(),
                layers_snapshot=layers_snapshot,
            )
        ]
        self._index = 0

    def push(
        self,
        operation: str,
        image: np.ndarray,
        parameters: Optional[Dict[str, Any]] = None,
        layers_snapshot: Any = None,
    ) -> None:
        if self._original is None:
            raise ValueError("Set original image before pushing history.")
        if image is None:
            raise ValueError("Image cannot be None.")

        # Discard any redo states if we branch from an earlier step
        if self._index < len(self._entries) - 1:
            self._entries = self._entries[: self._index + 1]

        self._entries.append(
            HistoryEntry(
                operation=operation,
                parameters=dict(parameters or {}),
                image=image.copy(),
                layers_snapshot=layers_snapshot,
            )
        )
        self._index = len(self._entries) - 1

    def can_undo(self) -> bool:
        return self._index > 0

    def can_redo(self) -> bool:
        return 0 <= self._index < len(self._entries) - 1

    def undo(self) -> np.ndarray:
        if not self.can_undo():
            raise ValueError("Nothing to undo.")
        self._index -= 1
        return self._entries[self._index].image.copy()

    def redo(self) -> np.ndarray:
        if not self.can_redo():
            raise ValueError("Nothing to redo.")
        self._index += 1
        return self._entries[self._index].image.copy()

    def restore_step(self, step_index: int) -> np.ndarray:
        if not 0 <= step_index < len(self._entries):
            raise IndexError("History step index out of range.")
        self._index = step_index
        return self._entries[self._index].image.copy()

    def reset_to_original(self) -> np.ndarray:
        if self._original is None:
            raise ValueError("No original image set.")
        return self.restore_step(0)

    @property
    def current_layers_snapshot(self) -> Any:
        if self._index < 0:
            return None
        return self._entries[self._index].layers_snapshot

    @property
    def current_image(self) -> Optional[np.ndarray]:
        if self._index < 0:
            return None
        return self._entries[self._index].image.copy()

    @property
    def original_image(self) -> Optional[np.ndarray]:
        return None if self._original is None else self._original.copy()

    @property
    def operation_count(self) -> int:
        return max(0, self._index)

    @property
    def last_operation(self) -> str:
        if self._index <= 0:
            return "None"
        return self._entries[self._index].operation

    def get_history_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "step": idx,
                "operation": entry.operation,
                "parameters": dict(entry.parameters),
                "active": idx == self._index,
            }
            for idx, entry in enumerate(self._entries)
        ]
