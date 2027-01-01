import os
import numpy as np
import pytest
import matplotlib.pyplot as plt

from app.core import (
    color_adjustments,
    color_ops,
    creative_effects,
    cv_tools,
    detail_and_perspective,
    drawing,
    frequency_domain,
    geometric,
    histogram,
    histogram_visualization,
    image_io,
    noise_models,
    quality_metrics,
    restoration,
    selection,
    spatial_filters,
    tone_adjustments,
    transformations,
)
from app.services.export_service import export_image
from app.services.history_manager import HistoryManager
from app.services.layer_manager import LayerStack
from app.services.project_service import load_project, save_project


class TestEdgeCasesAndChannelSafety:
    def _bgra_odd(self):
        img = np.random.default_rng(42).integers(0, 256, (111, 157, 4), dtype=np.uint8)
        img[:, :, 3] = 180
        return img

    def test_bgra_histogram_and_equalization(self):
        img = self._bgra_odd()
        eq = histogram.equalize_histogram(img)
        assert eq.shape == img.shape
        assert np.array_equal(eq[:, :, 3], img[:, :, 3])

        fig = histogram_visualization.plot_histogram(img)
        plt.close(fig)

    def test_bgra_all_presets_preserve_alpha(self):
        img = self._bgra_odd()
        for name in creative_effects.PRESET_NAMES:
            out = creative_effects.apply_preset(img, name, intensity=0.8)
            assert out.shape == img.shape, f"Preset {name} changed shape"
            assert np.array_equal(out[:, :, 3], img[:, :, 3]), f"Preset {name} corrupted alpha"

    def test_bgra_color_tone_detail_and_noise_preserve_alpha(self):
        img = self._bgra_odd()
        for fn in [
            lambda i: color_adjustments.adjust_temperature_tint(i, 20, -10),
            lambda i: color_adjustments.auto_white_balance(i),
            lambda i: color_adjustments.adjust_saturation(i, 1.3),
            lambda i: color_adjustments.adjust_vibrance(i, 0.5),
            lambda i: color_adjustments.adjust_hsl(i, "Blue", 15, 1.2, 5),
            lambda i: creative_effects.apply_vignette(i, 0.6, 0.8, 0.5),
            lambda i: creative_effects.auto_enhance(i),
            lambda i: tone_adjustments.adjust_exposure(i, 0.5),
            lambda i: tone_adjustments.adjust_highlights_shadows(i, 0.4, -0.3),
            lambda i: tone_adjustments.adjust_whites_blacks(i, 10, -10),
            lambda i: tone_adjustments.apply_tone_curve(i, [(0, 0), (128, 160), (255, 255)]),
            lambda i: detail_and_perspective.unsharp_mask(i, 1.2, 1.0, 2),
            lambda i: detail_and_perspective.reduce_noise(i, 5.0, 5.0),
            lambda i: spatial_filters.add_salt_and_pepper_noise(i, 0.05, 0.05, seed=1),
            lambda i: noise_models.add_salt_and_pepper_noise(i, 0.05, 0.05, seed=1),
            lambda i: noise_models.add_random_valued_impulse_noise(i, 0.05, seed=1),
        ]:
            out = fn(img)
            assert out.shape == img.shape
            assert np.array_equal(out[:, :, 3], img[:, :, 3])

        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        mask[20:26, 20:26] = 255
        healed = detail_and_perspective.spot_heal(img, mask, "telea", 3)
        assert healed.shape == img.shape
        assert np.array_equal(healed[:, :, 3], img[:, :, 3])

    def test_odd_non_square_frequency_domain_and_crop(self):
        img = np.random.default_rng(7).integers(0, 256, (333, 501, 3), dtype=np.uint8)
        assert frequency_domain.magnitude_spectrum(img).shape == (333, 501)
        assert frequency_domain.phase_spectrum(img).shape == (333, 501)
        for mask in [
            frequency_domain.ideal_lowpass_filter(img.shape, 1),
            frequency_domain.ideal_highpass_filter(img.shape, 500),
            frequency_domain.butterworth_highpass_filter(img.shape, 30, 4),
            frequency_domain.gaussian_highpass_filter(img.shape, 1),
        ]:
            filtered = frequency_domain.apply_frequency_filter(img, mask)
            assert filtered.shape == (333, 501)

        hp, th = frequency_domain.highpass_with_threshold(img, 50, 4, 127)
        assert hp.shape == (333, 501) and th.shape == (333, 501)

        cropped = geometric.crop_image(img, 5, 7, 101, 77)
        assert cropped.shape == (77, 101, 3)

    def test_large_image_safe_downscale(self):
        huge = np.zeros((3000, 4000, 3), dtype=np.uint8)
        safe = image_io.resize_if_too_large(huge, max_dimension=1920)
        assert max(safe.shape[:2]) == 1920
        assert safe.shape[1] == 1920 and safe.shape[0] == 1440

    def test_extreme_values_no_crash(self):
        zero = np.zeros((32, 32, 3), dtype=np.uint8)
        assert quality_metrics.calculate_snr(zero, zero + 10) == 0.0
        assert tone_adjustments.adjust_exposure(zero + 100, -100).shape == zero.shape
        assert tone_adjustments.adjust_exposure(zero + 100, 100).shape == zero.shape
        assert cv_tools.watershed_segmentation(zero).shape == zero.shape
        assert detail_and_perspective.reduce_noise(zero, 0, 0).shape == zero.shape
        assert histogram.equalize_gray(np.zeros((32, 32), dtype=np.uint8)).shape == (32, 32)

    def test_layer_lock_snapshot_and_composited_export(self, tmp_path):
        stack = LayerStack()
        bg = np.full((20, 20, 3), 100, dtype=np.uint8)
        top = np.full((20, 20, 3), 200, dtype=np.uint8)
        stack.set_background(bg)
        idx = stack.add_layer("Top", top, opacity=0.5, blend_mode="Normal")
        snap = stack.snapshot()

        stack.set_locked(idx, True)
        with pytest.raises(ValueError):
            stack.update_layer_image(idx, bg)
        with pytest.raises(ValueError):
            stack.set_opacity(idx, 0.2)
        with pytest.raises(ValueError):
            stack.set_blend_mode(idx, "Multiply")
        with pytest.raises(ValueError):
            stack.rename_layer(idx, "Nope")
        with pytest.raises(ValueError):
            stack.remove_layer(idx)

        stack.restore_snapshot(snap)
        assert not stack.layers[idx].locked
        comp = stack.composite()
        assert comp[0, 0, 0] == 150

        # Export composited image to PNG, JPG, BMP
        for ext in (".png", ".jpg", ".bmp"):
            out_path = str(tmp_path / f"comp{ext}")
            info = export_image(out_path, comp, jpeg_quality=95)
            assert os.path.isfile(out_path) and info["exported_size_bytes"] > 0

        # Save/load .mps preserves layers, blend mode, opacity
        stack.set_blend_mode(idx, "Multiply")
        stack.set_opacity(idx, 0.75)
        mps_path = str(tmp_path / "layers.mps")
        save_project(mps_path, stack, {"author": "qa"})
        loaded, _ = load_project(mps_path)
        assert len(loaded.layers) == 2
        assert loaded.layers[1].blend_mode == "Multiply"
        assert abs(loaded.layers[1].opacity - 0.75) < 1e-6

        # History undo/redo branching
        hm = HistoryManager()
        hm.set_original(bg, layers_snapshot=snap)
        hm.push("Step1", bg + 10)
        hm.push("Step2", bg + 20)
        hm.undo()
        assert hm.can_redo()
        hm.push("Branch", bg + 50)
        assert not hm.can_redo()
        assert hm.current_image[0, 0, 0] == 150
