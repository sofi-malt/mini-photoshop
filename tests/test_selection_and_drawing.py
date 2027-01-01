import os
import numpy as np
import pytest

from app.core import drawing, selection
from app.services import preferences_service as prefs_svc


class TestSelection:
    def test_rect_and_ellipse_masks(self):
        rm = selection.rect_selection_mask((50, 60), 10, 10, 20, 15)
        assert rm.shape == (50, 60)
        assert rm[15, 15] == 255
        assert rm[5, 5] == 0
        assert selection.mask_bounding_box(rm) == (10, 10, 20, 15)

        em = selection.ellipse_selection_mask((50, 60), 10, 10, 20, 20)
        assert em[20, 20] == 255
        assert em[10, 10] == 0  # corner outside ellipse

    def test_freehand_mask(self):
        pts = [(10, 10), (40, 10), (40, 40), (10, 40)]
        fm = selection.freehand_selection_mask((50, 50), pts)
        assert fm[25, 25] == 255
        assert fm[2, 2] == 0

    def test_color_selection_and_invert(self):
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        img[:, 10:] = (200, 100, 50)
        cm = selection.color_selection_mask(img, (200, 100, 50), tolerance=15)
        assert cm[5, 15] == 255
        assert cm[5, 2] == 0

        inv = selection.invert_selection_mask(cm)
        assert inv[5, 15] == 0
        assert inv[5, 2] == 255

    def test_move_and_resize_mask(self):
        rm = selection.rect_selection_mask((60, 60), 10, 10, 10, 10)
        moved = selection.move_mask(rm, 15, 5)
        assert selection.mask_bounding_box(moved) == (25, 15, 10, 10)

        resized = selection.resize_mask(rm, 5, 5, 20, 30)
        assert selection.mask_bounding_box(resized) == (5, 5, 20, 30)

    def test_apply_with_mask_respects_region_and_channels(self):
        orig = np.full((30, 30, 3), 50, dtype=np.uint8)
        proc = np.full((30, 30, 3), 200, dtype=np.uint8)
        mask = selection.rect_selection_mask((30, 30), 10, 10, 10, 10)
        out = selection.apply_with_mask(orig, proc, mask)
        assert out[15, 15, 0] == 200
        assert out[2, 2, 0] == 50

        # Grayscale processed image onto BGR original
        gray_proc = np.full((30, 30), 180, dtype=np.uint8)
        out_gray = selection.apply_with_mask(orig, gray_proc, mask)
        assert out_gray.shape == orig.shape
        assert out_gray[15, 15, 0] == 180
        assert out_gray[2, 2, 0] == 50


class TestDrawingAndRetouching:
    def test_create_blank_image(self):
        g = drawing.create_blank_image(40, 30, color=(128,), channels=1)
        assert g.shape == (30, 40)
        assert g[0, 0] == 128

        rgb = drawing.create_blank_image(40, 30, color=(10, 20, 30), channels=3)
        assert rgb.shape == (30, 40, 3)
        assert tuple(rgb[0, 0]) == (10, 20, 30)

        rgba = drawing.create_blank_image(40, 30, color=(0, 0, 0, 0), channels=4)
        assert rgba.shape == (30, 40, 4)
        assert rgba[0, 0, 3] == 0

        with pytest.raises(ValueError):
            drawing.create_blank_image(0, 10)

    def test_compute_aspect_crop_rect(self):
        x, y, w, h = drawing.compute_aspect_crop_rect(200, 100, 10, 10, 100, 80, aspect_ratio=1.0)
        assert w == h
        assert x + w <= 200 and y + h <= 100

        x, y, w, h = drawing.compute_aspect_crop_rect(160, 120, 0, 0, 160, 120, aspect_ratio=16.0 / 9.0)
        assert abs((w / h) - (16.0 / 9.0)) < 0.05

    def test_brush_pencil_eraser(self):
        img = np.full((50, 50, 3), 255, dtype=np.uint8)
        brushed = drawing.draw_brush_stroke(img, [(10, 25), (40, 25)], color=(0, 0, 255), size=8, hardness=0.8)
        assert brushed[25, 25, 2] == 255 and brushed[25, 25, 0] < 50

        penciled = drawing.draw_pencil_stroke(img, [(5, 5), (30, 30)], color=(0, 0, 0), size=2)
        assert penciled[5, 5, 0] == 0

        rgba = np.full((50, 50, 4), 255, dtype=np.uint8)
        erased = drawing.erase_stroke(rgba, [(25, 25)], size=10, hardness=1.0)
        assert erased[25, 25, 3] == 0
        assert erased[0, 0, 3] == 255

    def test_brush_respects_selection_mask(self):
        img = np.full((40, 40, 3), 255, dtype=np.uint8)
        mask = selection.rect_selection_mask((40, 40), 0, 0, 20, 40)
        out = drawing.draw_brush_stroke(img, [(5, 20), (35, 20)], color=(0, 0, 0), size=10, mask=mask)
        assert out[20, 10, 0] == 0
        assert out[20, 30, 0] == 255

    def test_flood_fill_gradient_text_shapes(self):
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        filled = drawing.flood_fill(img, 10, 10, color=(0, 255, 0), tolerance=10)
        assert tuple(filled[10, 10]) == (0, 255, 0)

        grad = drawing.draw_gradient(img, (0, 0), (79, 0), (0, 0, 0), (255, 255, 255))
        assert grad[0, 0, 0] < 5
        assert grad[0, 79, 0] > 250

        txt = drawing.draw_text(img, "Hi", (10, 40), font_scale=1.0, color=(255, 255, 255), thickness=2)
        assert np.any(txt > 0)

        for st in ("rectangle", "ellipse", "line", "arrow"):
            drawn = drawing.draw_shape(img, st, (10, 10), (50, 40), color=(255, 0, 0), thickness=2)
            assert np.any(drawn > 0)

        with pytest.raises(ValueError):
            drawing.flood_fill(img, 999, 999, (0, 0, 0))

    def test_retouching_tools(self):
        # Test exact pixel cloning offset
        img = np.zeros((60, 60, 3), dtype=np.uint8)
        img[5:15, 5:15] = (0, 200, 100)
        cloned = drawing.clone_stamp_stroke(img, dst_points=[(40, 40)], src_origin=(10, 10), dst_origin=(40, 40), size=12, hardness=1.0)
        assert tuple(cloned[40, 40]) == (0, 200, 100)

        # Test healing removes a bright blemish
        dirty = np.full((60, 60, 3), 100, dtype=np.uint8)
        dirty[28:32, 28:32] = 255
        healed = drawing.heal_stroke(dirty, [(30, 30)], size=10, method="telea", radius=5)
        assert healed[30, 30, 0] < 160

        # Test blur and sharpen brushes execute and modify target region
        checker = np.zeros((40, 40, 3), dtype=np.uint8)
        checker[::2, ::2] = 255
        blurred = drawing.blur_brush_stroke(checker, [(20, 20)], size=14, hardness=1.0, strength=9)
        assert not np.array_equal(blurred, checker)
        assert np.array_equal(blurred[0:3, 0:3], checker[0:3, 0:3])

        sharpened = drawing.sharpen_brush_stroke(blurred, [(20, 20)], size=14, hardness=1.0, strength=1.5)
        assert sharpened.shape == checker.shape


class TestPreferencesService:
    def test_load_save_recent_and_corrupt_recovery(self, tmp_path):
        pref_path = str(tmp_path / "prefs.json")
        prefs = prefs_svc.load_preferences(pref_path)
        assert prefs["theme"] == "dark"

        prefs["theme"] = "light"
        prefs_svc.save_preferences(prefs, pref_path)
        loaded = prefs_svc.load_preferences(pref_path)
        assert loaded["theme"] == "light"

        prefs_svc.add_recent_file(loaded, "C:/img/a.png", pref_path)
        prefs_svc.add_recent_file(loaded, "C:/img/b.png", pref_path)
        prefs_svc.add_recent_file(loaded, "C:/img/a.png", pref_path)
        reloaded = prefs_svc.load_preferences(pref_path)
        assert len(reloaded["recent_files"]) == 2
        assert reloaded["recent_files"][0].endswith("a.png")

        # Corrupt JSON safely returns defaults
        with open(pref_path, "w", encoding="utf-8") as f:
            f.write("{corrupt")
        fallback = prefs_svc.load_preferences(pref_path)
        assert fallback["theme"] == "dark"
