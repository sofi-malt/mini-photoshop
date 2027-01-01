import os
import numpy as np
import pytest

from app.services.layer_manager import LayerStack
from app.services.project_service import load_project, save_project


class TestLayerStack:
    def test_layer_operations_and_composite(self):
        stack = LayerStack()
        bg = np.full((10, 10, 3), 100, dtype=np.uint8)
        fg = np.full((10, 10, 3), 200, dtype=np.uint8)

        stack.set_background(bg)
        assert len(stack.layers) == 1
        assert stack.composite()[0, 0, 0] == 100

        idx = stack.add_layer("Overlay", fg, opacity=0.5)
        assert idx == 1
        assert stack.composite()[0, 0, 0] == 150

        stack.set_visibility(1, False)
        assert stack.composite()[0, 0, 0] == 100

        stack.set_visibility(1, True)
        stack.move_down(1)
        assert stack.layers[0].name == "Overlay"

    def test_blend_modes_duplicate_rename_lock(self):
        stack = LayerStack()
        bg = np.full((10, 10, 3), 128, dtype=np.uint8)
        fg = np.full((10, 10, 3), 128, dtype=np.uint8)
        stack.set_background(bg)
        idx = stack.add_layer("Top", fg, opacity=1.0, blend_mode="Multiply")
        comp = stack.composite()
        assert comp[0, 0, 0] < 128

        dup_idx = stack.duplicate_layer(idx)
        assert stack.layers[dup_idx].name == "Top Copy"
        stack.rename_layer(dup_idx, "Renamed")
        assert stack.layers[dup_idx].name == "Renamed"

        stack.set_locked(dup_idx, True)
        with pytest.raises(ValueError):
            stack.remove_layer(dup_idx)

    def test_mps_project_save_and_load(self, tmp_path):
        stack = LayerStack()
        bg = np.full((12, 12, 3), 90, dtype=np.uint8)
        stack.set_background(bg)
        stack.add_layer("FX", np.full((12, 12, 3), 180, dtype=np.uint8), opacity=0.6, blend_mode="Screen")

        proj_path = str(tmp_path / "demo.mps")
        saved = save_project(proj_path, stack, {"author": "student"})
        assert os.path.isfile(saved)

        loaded_stack, meta = load_project(saved)
        assert meta["author"] == "student"
        assert len(loaded_stack.layers) == 2
        assert loaded_stack.layers[1].blend_mode == "Screen"
