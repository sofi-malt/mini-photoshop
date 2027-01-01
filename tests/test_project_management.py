import os
import numpy as np
import pytest

from app.services.history_manager import HistoryManager
from app.services.layer_manager import LayerStack
from app.services.project_service import (
    clear_recovery,
    get_recent_projects,
    load_project,
    load_recovery,
    record_recent_project,
    remove_recent_project,
    save_project,
    save_recovery,
)


class TestProjectManagement:
    def test_atomic_save_backup_and_history(self, tmp_path):
        stack = LayerStack()
        img = np.full((12, 12, 3), 100, dtype=np.uint8)
        stack.set_background(img)

        hm = HistoryManager()
        hm.set_original(img)
        hm.push("Brightness", img, {"value": 10})

        proj_path = str(tmp_path / "test.mps")
        save_project(proj_path, stack, {"title": "v1"}, history_manager=hm)
        save_project(proj_path, stack, {"title": "v2"}, history_manager=hm)

        assert os.path.isfile(f"{proj_path}.bak")
        loaded_stack, meta = load_project(proj_path)
        assert meta["title"] == "v2"
        assert len(meta["history"]) == 2
        assert len(loaded_stack.layers) == 1

    def test_corrupted_and_missing_project(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_project(str(tmp_path / "missing.mps"))

        bad_path = str(tmp_path / "bad.mps")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        with pytest.raises(ValueError):
            load_project(bad_path)

    def test_autosave_recovery_and_recent_projects(self, tmp_path):
        stack = LayerStack()
        stack.set_background(np.zeros((8, 8, 3), dtype=np.uint8))
        rec_dir = str(tmp_path / "rec")
        save_recovery(stack, {"auto": True}, recovery_dir=rec_dir)

        recovered = load_recovery(recovery_dir=rec_dir)
        assert recovered is not None
        assert recovered[1]["auto"] is True

        clear_recovery(recovery_dir=rec_dir)
        assert load_recovery(recovery_dir=rec_dir) is None

        reg = str(tmp_path / "recent.json")
        p1 = str(tmp_path / "a.mps")
        record_recent_project(p1, registry_path=reg)
        assert len(get_recent_projects(reg)) == 1
        remove_recent_project(p1, registry_path=reg)
        assert len(get_recent_projects(reg)) == 0
