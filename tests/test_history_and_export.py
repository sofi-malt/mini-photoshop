import os
import numpy as np
import pytest

from app.services.history_manager import HistoryManager
from app.services.export_service import export_image, export_processing_report


class TestHistoryAndExport:
    def test_history_undo_redo_and_branching(self):
        hm = HistoryManager()
        orig = np.zeros((10, 10), dtype=np.uint8)
        step1 = np.full((10, 10), 50, dtype=np.uint8)
        step2 = np.full((10, 10), 100, dtype=np.uint8)
        step_branch = np.full((10, 10), 200, dtype=np.uint8)

        hm.set_original(orig)
        assert not hm.can_undo()
        assert hm.operation_count == 0

        hm.push("Brightness", step1, {"value": 50})
        hm.push("Brightness", step2, {"value": 50})
        assert hm.operation_count == 2
        assert hm.last_operation == "Brightness"

        undone = hm.undo()
        assert undone[0, 0] == 50
        assert hm.can_redo()

        redone = hm.redo()
        assert redone[0, 0] == 100

        hm.undo()
        hm.push("Invert", step_branch)
        assert not hm.can_redo()
        assert hm.current_image[0, 0] == 200

        reset = hm.reset_to_original()
        assert reset[0, 0] == 0

    def test_export_image_and_report(self, tmp_path):
        img = np.full((20, 20, 3), 120, dtype=np.uint8)
        out_jpg = str(tmp_path / "out.jpg")
        info = export_image(out_jpg, img, jpeg_quality=80)
        assert os.path.isfile(out_jpg)
        assert info["format"] == "JPG"
        assert info["exported_size_bytes"] > 0

        report_path = str(tmp_path / "report.md")
        export_processing_report(
            report_path,
            {"dimensions": "20 x 20"},
            [{"step": 0, "operation": "Original Image", "parameters": {}, "active": True}],
            export_info=info,
        )
        assert os.path.isfile(report_path)
        with open(report_path, "r", encoding="utf-8") as f:
            text = f.read()
        assert "Mini Photo Shop" in text
        assert "Original Image" in text

    def test_export_invalid_quality(self, tmp_path):
        img = np.zeros((10, 10), dtype=np.uint8)
        with pytest.raises(ValueError):
            export_image(str(tmp_path / "bad.jpg"), img, jpeg_quality=150)
