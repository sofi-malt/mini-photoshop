import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from PySide6.QtWidgets import QApplication, QMessageBox
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 not installed in this Python environment")
class TestUISmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        cls.pref_file = os.path.join("exports", "user_preferences.json")
        cls.had_prefs = os.path.isfile(cls.pref_file)
        if cls.had_prefs:
            with open(cls.pref_file, "r", encoding="utf-8") as f:
                cls.old_prefs = f.read()
        else:
            cls.old_prefs = None

    @classmethod
    def tearDownClass(cls):
        if cls.had_prefs:
            with open(cls.pref_file, "w", encoding="utf-8") as f:
                f.write(cls.old_prefs)
        elif os.path.isfile(cls.pref_file):
            os.remove(cls.pref_file)

    def _make_window(self, initial_image=None):
        from app.main import MiniPhotoShop
        win = MiniPhotoShop(initial_image=initial_image, check_recovery=False)
        win.prefs["confirm_destructive"] = False
        return win

    def _sample_bgr(self, h=160, w=220):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = np.linspace(20, 220, w, dtype=np.uint8)
        img[:, :, 2] = np.linspace(220, 20, h, dtype=np.uint8)[:, None]
        img[40:100, 60:140] = (80, 170, 230)
        return img

    def test_empty_state_actions_do_not_crash(self):
        win = self._make_window(initial_image=None)
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "information"):
            win.undo_action()
            win.redo_action()
            win.reset_image()
            win.copy_image()
            win.print_image()
            win.close_image()
            win.convert_grayscale()
            win.apply_editor_operation()
            win.apply_enhancement()
            win.apply_filter()
            win.apply_cv_tool()
            win.apply_frequency_tool()
            win.apply_restoration_tool()
            win.apply_pro_editing_tool()
            win.apply_pro_preset()
            win.invert_selection()
            win.clear_selection()
            win.toggle_before_after()
            win._toggle_layer_visibility()
            win._duplicate_active_layer()
            win._move_layer_up()
            win._move_layer_down()
            win._delete_active_layer()
            win._on_layer_opacity_changed(50)
            win._on_blend_mode_changed("Multiply")
        win.dirty = False
        win.close()

    def test_full_workflow_tools_layers_history_and_modules(self):
        img = self._sample_bgr()
        win = self._make_window(initial_image=img)

        # Switch through all 13 module tabs
        for idx in range(win.pages.count()):
            win._on_nav_changed(idx)

        # Select every tool in left dock
        for tid in win._tool_buttons:
            win._set_tool(tid)

        # Selection masking test: apply Image Negative strictly inside rect
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        mask[10:40, 10:40] = 255
        win.canvas.set_selection_mask(mask)
        win._on_selection_updated(mask)
        win.sel_only_chk.setChecked(True)
        win.enhance_op.setCurrentText("Image Negative")
        win.apply_enhancement()
        curr = win.history.current_image
        self.assertNotEqual(int(curr[20, 20, 0]), int(img[20, 20, 0]))
        self.assertEqual(int(curr[120, 180, 0]), int(img[120, 180, 0]))

        # Before/After toggle must NOT overwrite edits
        win.toggle_before_after()
        self.assertTrue(win.showing_before)
        win.toggle_before_after()
        self.assertFalse(win.showing_before)
        self.assertNotEqual(int(win.history.current_image[20, 20, 0]), int(img[20, 20, 0]))

        # Drawing & retouching respect selection mask
        win.clear_selection()
        win._on_stroke_completed("brush", [(15, 15), (45, 45)], {})
        win._on_stroke_completed("pencil", [(5, 5), (20, 5)], {})
        win._on_stroke_completed("eraser", [(100, 100)], {})
        win._on_stroke_completed("blur_brush", [(90, 70)], {})
        win._on_stroke_completed("sharpen_brush", [(90, 70)], {})
        win._on_stroke_completed("heal", [(90, 70)], {})
        win._on_stroke_completed("clone", [(130, 130)], {"clone_source": (90, 70)})
        win._on_shape_completed("rect", (10, 10), (50, 50), {})
        win._on_shape_completed("ellipse", (20, 20), (60, 60), {})
        win._on_shape_completed("line", (0, 0), (50, 50), {})
        win._on_shape_completed("arrow", (10, 100), (80, 120), {})
        win._on_shape_completed("gradient", (0, 0), (100, 0), {})

        # Layer operations + lock guard + delete last guard
        with patch.object(QMessageBox, "warning"):
            win._duplicate_active_layer()
            self.assertEqual(len(win.layers.layers), 2)
            win._on_blend_mode_changed("Multiply")
            win._on_layer_opacity_changed(50)
            win._move_layer_down()
            win._move_layer_up()
            win._toggle_layer_lock()
            win._on_layer_opacity_changed(10)  # blocked while locked
            self.assertEqual(win.layers.layers[win.layers.active_index].opacity, 0.5)
            win._delete_active_layer()  # blocked while locked
            self.assertEqual(len(win.layers.layers), 2)
            win._toggle_layer_lock()
            win._delete_active_layer()
            self.assertEqual(len(win.layers.layers), 1)
            win._delete_active_layer()  # blocked: last layer
            self.assertEqual(len(win.layers.layers), 1)

        # Undo/Redo branching & Reset
        win.undo_action()
        self.assertTrue(win.history.can_redo())
        win._commit_result("Branch Neg", 255 - win.history.current_image, respect_selection=False)
        self.assertFalse(win.history.can_redo())
        win.reset_image()
        self.assertEqual(win.history.operation_count, 0)

        # Missing recent file warning instead of crash
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.No) as warn_mock:
            win._load_image_from_path("C:/nonexistent/does_not_exist_12345.png")
            warn_mock.assert_called()

        # BGRA image through presets/equalize/heal/filters
        bgra = np.full((60, 81, 4), 120, dtype=np.uint8)
        bgra[:, :, 3] = 200
        win.layers.set_background(bgra)
        win.history.set_original(bgra, layers_snapshot=win.layers.snapshot())
        win._update_previews()
        win.preset_combo.setCurrentText("Sepia")
        win.apply_pro_preset()

        # Save .mps & export composited image
        with tempfile.TemporaryDirectory() as td:
            from app.services.project_service import load_project, save_project
            mps = os.path.join(td, "smoke.mps")
            save_project(mps, win.layers, {"test": True}, history_manager=win.history)
            loaded, meta = load_project(mps)
            self.assertTrue(meta["test"])
            self.assertEqual(len(loaded.layers), len(win.layers.layers))

        win.dirty = False
        win.close()


if __name__ == "__main__":
    unittest.main()
