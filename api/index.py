"""Vercel-ready FastAPI backend for Mini Photo Shop Web Studio.

Reuses all pure-Python digital image processing and computer vision modules
from ``app.core`` without importing PySide6 or Matplotlib.
"""

from __future__ import annotations

import base64
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core import (  # noqa: E402
    color_adjustments,
    color_ops,
    creative_effects,
    cv_tools,
    detail_and_perspective,
    frequency_domain,
    geometric,
    histogram,
    image_io,
    image_properties,
    noise_models,
    quality_metrics,
    restoration,
    spatial_filters,
    tone_adjustments,
    transformations,
)

MAX_DECODED_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
MAX_RESPONSE_B64_CHARS = 3_600_000  # Keep under Vercel 4.5 MB response limit
MAX_SLOW_OP_DIM = 280
MAX_DENOISE_DIM = 900

CURRICULUM_PATH = ROOT_DIR / "curriculum" / "chapter_registry.json"
PUBLIC_DIR = ROOT_DIR / "public"

app = FastAPI(
    title="Mini Photo Shop API",
    version="1.0.0",
    description="Cross-Platform Computer Vision Learning & Image Processing API",
    redirect_slashes=False,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class ImagePayload(BaseModel):
    image: str = Field(..., description="Base64 or data URL encoded image")


class ProcessRequest(BaseModel):
    image: str = Field(..., description="Base64 or data URL encoded image")
    original_image: Optional[str] = Field(
        default=None, description="Optional reference original for MSE/SNR metrics"
    )
    operation: str = Field(..., description="Processing operation identifier")
    params: Dict[str, Any] = Field(default_factory=dict)


class MetricsRequest(BaseModel):
    original: str
    processed: str


class ExportRequest(BaseModel):
    image: str
    format: str = "png"
    quality: int = 92
    width: Optional[int] = None
    height: Optional[int] = None


# ---------------------------------------------------------------------------
# Image codec helpers
# ---------------------------------------------------------------------------


def _decode_image(data: str) -> np.ndarray:
    """Decode a base64 string or data URL into an 8-bit NumPy image (BGR/BGRA/Gray)."""
    if not data or not isinstance(data, str):
        raise HTTPException(status_code=400, detail="Missing image data.")
    b64_part = data.split(",", 1)[1] if "," in data else data
    try:
        raw = base64.b64decode(b64_part, validate=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    if not raw:
        raise HTTPException(status_code=400, detail="Empty image payload.")
    if len(raw) > MAX_DECODED_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit. Resize before uploading.")

    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes.")

    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _has_alpha(img: np.ndarray) -> bool:
    return img.ndim == 3 and img.shape[2] == 4


def _encode_data_url(img: np.ndarray, fmt: str = "png", quality: int = 92) -> Dict[str, Any]:
    """Encode a NumPy image to a data URL while staying within serverless limits."""
    img = np.ascontiguousarray(img)
    if img.dtype != np.uint8:
        img = np.clip(np.round(img), 0, 255).astype(np.uint8)

    chosen_fmt = fmt.lower().lstrip(".")
    if chosen_fmt in ("jpg", "jpeg"):
        chosen_fmt = "jpeg"
    elif chosen_fmt not in ("png", "bmp"):
        chosen_fmt = "png"

    if chosen_fmt == "jpeg" and _has_alpha(img):
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def _encode(target_fmt: str, q: int) -> bytes:
        if target_fmt == "jpeg":
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(q, 10, 100))])
        elif target_fmt == "bmp":
            ok, buf = cv2.imencode(".bmp", img)
        else:
            ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode output image.")
        return buf.tobytes()

    raw = _encode(chosen_fmt, quality)
    b64 = base64.b64encode(raw).decode("ascii")
    note = None

    # Stay safely under Vercel's 4.5 MB serverless response payload cap.
    if len(b64) > MAX_RESPONSE_B64_CHARS and not _has_alpha(img) and chosen_fmt == "png":
        for fallback_q in (92, 82, 72):
            raw_jpg = _encode("jpeg", fallback_q)
            b64_jpg = base64.b64encode(raw_jpg).decode("ascii")
            if len(b64_jpg) <= MAX_RESPONSE_B64_CHARS or fallback_q == 72:
                raw, b64, chosen_fmt = raw_jpg, b64_jpg, "jpeg"
                note = f"Encoded as JPEG (q={fallback_q}) to stay within serverless payload limit."
                break

    mime = f"image/{chosen_fmt}"
    return {
        "data_url": f"data:{mime};base64,{b64}",
        "format": chosen_fmt,
        "byte_size": len(raw),
        "note": note,
    }


def _downscale_if_needed(img: np.ndarray, max_dim: int) -> tuple[np.ndarray, bool]:
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return img, False
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), True


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGRA2BGR), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _compute_histogram_bundle(img: np.ndarray) -> Dict[str, Any]:
    gray = _ensure_gray(img)
    gray_hist = histogram.calculate_histogram(gray)
    norm_hist = histogram.normalized_histogram(gray)
    cdf = histogram.cumulative_distribution(gray)
    stats = histogram.histogram_statistics(gray)
    eq_table = histogram.equalization_table(gray)

    channels: Dict[str, List[int]] = {"gray": [int(v) for v in gray_hist]}
    if img.ndim == 3 and img.shape[2] >= 3:
        b, g, r = cv2.split(img[:, :, :3])
        channels["r"] = [int(v) for v in histogram.calculate_histogram(r)]
        channels["g"] = [int(v) for v in histogram.calculate_histogram(g)]
        channels["b"] = [int(v) for v in histogram.calculate_histogram(b)]

    table_rows = [
        {
            "intensity": int(eq_table["intensity"][i]),
            "frequency": int(eq_table["frequency"][i]),
            "probability": round(float(eq_table["probability"][i]), 6),
            "cdf": round(float(eq_table["cdf"][i]), 6),
            "mapped_intensity": int(eq_table["mapped_intensity"][i]),
        }
        for i in range(256)
    ]

    return {
        "channels": channels,
        "normalized": [round(float(v), 6) for v in norm_hist],
        "cdf": [round(float(v), 6) for v in cdf],
        "statistics": stats,
        "equalization_table": table_rows,
    }


def _safe_float_metric(val: float) -> Optional[float]:
    if math.isinf(val) or math.isnan(val):
        return None
    return round(float(val), 4)


# ---------------------------------------------------------------------------
# Tone curve presets
# ---------------------------------------------------------------------------

CURVE_PRESETS: Dict[str, List[List[int]]] = {
    "linear": [[0, 0], [64, 64], [128, 128], [192, 192], [255, 255]],
    "s_curve": [[0, 0], [64, 46], [128, 128], [192, 210], [255, 255]],
    "high_contrast": [[0, 0], [48, 22], [128, 128], [208, 234], [255, 255]],
    "fade": [[0, 26], [64, 78], [128, 132], [192, 192], [255, 240]],
    "brighten": [[0, 0], [64, 92], [128, 160], [192, 218], [255, 255]],
    "darken": [[0, 0], [64, 42], [128, 98], [192, 168], [255, 255]],
}


def _apply_adjust_pipeline(img: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
    out = img.copy()

    ev = float(p.get("exposure", 0.0))
    if abs(ev) > 1e-4:
        out = tone_adjustments.adjust_exposure(out, ev)

    bright = int(round(float(p.get("brightness", 0))))
    if bright != 0:
        out = color_ops.adjust_brightness(out, int(np.clip(bright, -255, 255)))

    contrast_val = float(p.get("contrast", 1.0))
    if abs(contrast_val - 1.0) > 1e-4:
        out = color_ops.adjust_contrast(out, max(0.0, contrast_val))

    highlights = float(p.get("highlights", 0.0))
    shadows = float(p.get("shadows", 0.0))
    if abs(highlights) > 1e-4 or abs(shadows) > 1e-4:
        out = tone_adjustments.adjust_highlights_shadows(out, highlights, shadows)

    whites = float(p.get("whites", 0.0))
    blacks = float(p.get("blacks", 0.0))
    if abs(whites) > 1e-4 or abs(blacks) > 1e-4:
        out = tone_adjustments.adjust_whites_blacks(out, whites, blacks)

    temp = float(p.get("temperature", 0.0))
    tint = float(p.get("tint", 0.0))
    if abs(temp) > 1e-4 or abs(tint) > 1e-4:
        out = color_adjustments.adjust_temperature_tint(out, temp, tint)

    sat = float(p.get("saturation", 1.0))
    if abs(sat - 1.0) > 1e-4:
        out = color_adjustments.adjust_saturation(out, max(0.0, sat))

    vib = float(p.get("vibrance", 0.0))
    if abs(vib) > 1e-4:
        out = color_adjustments.adjust_vibrance(out, vib)

    hsl_target = str(p.get("hsl_target", "All"))
    hsl_hue = float(p.get("hsl_hue", 0.0))
    hsl_sat = float(p.get("hsl_sat", 1.0))
    hsl_lum = float(p.get("hsl_lum", 0.0))
    if abs(hsl_hue) > 1e-4 or abs(hsl_sat - 1.0) > 1e-4 or abs(hsl_lum) > 1e-4:
        out = color_adjustments.adjust_hsl(out, hsl_target, hsl_hue, max(0.0, hsl_sat), hsl_lum)

    sharpness = float(p.get("sharpness", 0.0))
    if sharpness > 1e-4:
        out = detail_and_perspective.unsharp_mask(out, amount=sharpness, radius=1.2, threshold=0)

    return out


# ---------------------------------------------------------------------------
# Operation dispatcher
# ---------------------------------------------------------------------------


def _run_operation(img: np.ndarray, op: str, p: Dict[str, Any]) -> tuple[np.ndarray, Dict[str, Any], Optional[str]]:
    meta: Dict[str, Any] = {}
    extra_note: Optional[str] = None
    op = op.strip().lower()

    # --- Light, Tone & Color ---
    if op == "adjust_pipeline":
        result = _apply_adjust_pipeline(img, p)
    elif op == "exposure":
        result = tone_adjustments.adjust_exposure(img, float(p.get("ev", 0.0)))
    elif op == "brightness":
        result = color_ops.adjust_brightness(img, int(np.clip(int(p.get("value", 0)), -255, 255)))
    elif op == "contrast":
        result = color_ops.adjust_contrast(img, max(0.0, float(p.get("factor", 1.0))))
    elif op == "highlights_shadows":
        result = tone_adjustments.adjust_highlights_shadows(
            img, float(p.get("highlights", 0.0)), float(p.get("shadows", 0.0))
        )
    elif op == "whites_blacks":
        result = tone_adjustments.adjust_whites_blacks(
            img, float(p.get("whites", 0.0)), float(p.get("blacks", 0.0))
        )
    elif op == "temperature_tint":
        result = color_adjustments.adjust_temperature_tint(
            img, float(p.get("temp", 0.0)), float(p.get("tint", 0.0))
        )
    elif op == "auto_white_balance":
        result = color_adjustments.auto_white_balance(img)
    elif op == "saturation":
        result = color_adjustments.adjust_saturation(img, max(0.0, float(p.get("factor", 1.0))))
    elif op == "vibrance":
        result = color_adjustments.adjust_vibrance(img, float(p.get("strength", 0.0)))
    elif op == "hsl":
        result = color_adjustments.adjust_hsl(
            img,
            str(p.get("target_color", "All")),
            float(p.get("hue_shift", 0.0)),
            max(0.0, float(p.get("sat_scale", 1.0))),
            float(p.get("lum_shift", 0.0)),
        )
    elif op == "tone_curve":
        preset_key = str(p.get("preset", "")).lower()
        points = p.get("points") or CURVE_PRESETS.get(preset_key, CURVE_PRESETS["linear"])
        channel = str(p.get("channel", "RGB"))
        result = tone_adjustments.apply_tone_curve(img, points, channel=channel)

    # --- Presets & Creative ---
    elif op == "preset":
        preset_name = str(p.get("preset_name", "Natural"))
        intensity = float(p.get("intensity", 1.0))
        result = creative_effects.apply_preset(img, preset_name, intensity=intensity)
    elif op == "vignette":
        result = creative_effects.apply_vignette(
            img,
            intensity=float(p.get("intensity", 0.5)),
            radius=float(p.get("radius", 0.8)),
            feather=float(p.get("feather", 0.5)),
        )
    elif op == "auto_enhance":
        result = creative_effects.auto_enhance(img)

    # --- Image Enhancement ---
    elif op == "negative":
        result = transformations.negative(img)
    elif op == "log_transform":
        result = transformations.log_transform(img)
    elif op == "gamma_transform":
        result = transformations.gamma_transform(img, gamma=max(0.05, float(p.get("gamma", 1.5))))
    elif op == "equalize_histogram":
        result = histogram.equalize_histogram(img)
    elif op == "grayscale":
        result = image_io.convert_to_grayscale(img)
    elif op == "color_space":
        target = str(p.get("color_space", "RGB")).strip().upper()
        if target == "RGB":
            # Standard browser PNG display is already RGB; keep BGR order for cv2.imencode.
            result = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            result = color_ops.convert_color_space(img, target)
        meta["color_space"] = target

    # --- Geometry ---
    elif op == "resize":
        w = int(np.clip(int(p.get("width", img.shape[1])), 1, 3000))
        h = int(np.clip(int(p.get("height", img.shape[0])), 1, 3000))
        method = str(p.get("method", "bilinear")).lower()
        result = geometric.resize_image(img, w, h, method=method)
    elif op == "rotate":
        result = geometric.rotate_image(img, float(p.get("angle", 90)))
    elif op == "flip":
        result = geometric.flip_image(img, str(p.get("direction", "horizontal")))
    elif op == "crop":
        ih, iw = img.shape[:2]
        x = int(np.clip(int(p.get("x", 0)), 0, max(0, iw - 1)))
        y = int(np.clip(int(p.get("y", 0)), 0, max(0, ih - 1)))
        w = int(np.clip(int(p.get("width", iw - x)), 1, iw - x))
        h = int(np.clip(int(p.get("height", ih - y)), 1, ih - y))
        result = geometric.crop_image(img, x, y, w, h)
    elif op == "quantize":
        result = geometric.quantize_image(img, levels=int(np.clip(int(p.get("levels", 4)), 2, 256)))
    elif op == "reduce_sampling":
        result = geometric.reduce_sampling(img, factor=max(2, int(p.get("factor", 2))))
    elif op == "perspective":
        pts = p.get("points")
        if not pts or len(pts) != 4:
            raise ValueError("Perspective requires 4 corner points.")
        w = int(np.clip(int(p.get("width", img.shape[1])), 16, 2048))
        h = int(np.clip(int(p.get("height", img.shape[0])), 16, 2048))
        result = detail_and_perspective.perspective_transform(img, pts, w, h)

    # --- Spatial Filters ---
    elif op == "mean_filter":
        result = spatial_filters.mean_filter(img, size=int(p.get("size", 3)), border=str(p.get("border", "replicate")))
    elif op == "gaussian_filter":
        result = spatial_filters.gaussian_filter(img, size=int(p.get("size", 3)), border=str(p.get("border", "replicate")))
    elif op == "median_filter":
        result = spatial_filters.median_filter(img, size=int(p.get("size", 3)), border=str(p.get("border", "replicate")))
    elif op == "sharpen":
        result = spatial_filters.sharpen_image(img, strength=max(0.0, float(p.get("strength", 1.0))))
    elif op == "salt_and_pepper":
        result = spatial_filters.add_salt_and_pepper_noise(
            img,
            salt_prob=float(p.get("salt_prob", 0.02)),
            pepper_prob=float(p.get("pepper_prob", 0.02)),
            seed=p.get("seed"),
        )
    elif op in ("custom_correlation", "custom_convolution"):
        raw_kernel = p.get("kernel") or [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
        kernel = np.asarray(raw_kernel, dtype=np.float32)
        border = str(p.get("border", "replicate"))
        alpha = img[:, :, 3:4] if _has_alpha(img) else None
        base = img[:, :, :3] if alpha is not None else img
        if op == "custom_correlation":
            raw_res = spatial_filters.correlation(base, kernel, border=border)
        else:
            raw_res = spatial_filters.convolution(base, kernel, border=border)
            meta["rotated_kernel"] = np.flip(kernel, axis=(0, 1)).tolist()
        clipped = np.clip(np.round(raw_res), 0, 255).astype(np.uint8)
        result = np.concatenate([clipped, alpha], axis=2) if alpha is not None else clipped

    # --- Detail & Cleanup ---
    elif op == "unsharp_mask":
        result = detail_and_perspective.unsharp_mask(
            img,
            amount=float(p.get("amount", 1.0)),
            radius=float(p.get("radius", 1.0)),
            threshold=int(p.get("threshold", 0)),
        )
    elif op == "reduce_noise":
        work_img, shrunk = _downscale_if_needed(img, MAX_DENOISE_DIM)
        result = detail_and_perspective.reduce_noise(
            work_img,
            luminance_strength=float(p.get("luminance_strength", 10.0)),
            color_strength=float(p.get("color_strength", 10.0)),
        )
        if shrunk:
            extra_note = f"Downscaled to max {MAX_DENOISE_DIM}px for fast Non-Local Means denoising."

    # --- Computer Vision Tools ---
    elif op == "global_threshold":
        result = cv_tools.global_threshold(img, thresh=int(p.get("thresh", 127)))
    elif op == "inverse_threshold":
        result = cv_tools.inverse_threshold(img, thresh=int(p.get("thresh", 127)))
    elif op == "otsu_threshold":
        result = cv_tools.otsu_threshold(img)
    elif op == "adaptive_threshold":
        block = int(p.get("block_size", 11))
        if block % 2 == 0:
            block += 1
        result = cv_tools.adaptive_threshold(img, block_size=max(3, block), c=int(p.get("c", 2)))
    elif op == "sobel_edges":
        result = cv_tools.sobel_edges(img, ksize=int(p.get("ksize", 3)))
    elif op == "canny_edges":
        result = cv_tools.canny_edges(
            img,
            low_threshold=int(p.get("low_threshold", 50)),
            high_threshold=int(p.get("high_threshold", 150)),
        )
    elif op == "shi_tomasi_corners":
        result = cv_tools.shi_tomasi_corners(
            img,
            max_corners=int(p.get("max_corners", 50)),
            quality_level=float(p.get("quality_level", 0.01)),
            min_distance=float(p.get("min_distance", 10)),
        )
    elif op == "erode":
        ks = int(p.get("kernel_size", 3))
        if ks % 2 == 0:
            ks += 1
        result = cv_tools.erode_image(img, kernel_size=max(1, ks), iterations=max(1, int(p.get("iterations", 1))))
    elif op == "dilate":
        ks = int(p.get("kernel_size", 3))
        if ks % 2 == 0:
            ks += 1
        result = cv_tools.dilate_image(img, kernel_size=max(1, ks), iterations=max(1, int(p.get("iterations", 1))))
    elif op == "kmeans":
        work_img, shrunk = _downscale_if_needed(img, 1024)
        result = cv_tools.kmeans_segmentation(work_img, k=int(np.clip(int(p.get("k", 3)), 2, 16)))
        if shrunk:
            extra_note = "Downscaled to max 1024px for fast K-means clustering."
    elif op == "watershed":
        result = cv_tools.watershed_segmentation(img)
    elif op == "count_objects":
        result, count = cv_tools.count_objects_contours(img)
        meta["object_count"] = int(count)

    # --- Chapter 4: Frequency Domain ---
    elif op == "magnitude_spectrum":
        result = frequency_domain.magnitude_spectrum(img)
    elif op == "phase_spectrum":
        result = frequency_domain.phase_spectrum(img)
    elif op == "ilpf":
        cutoff = max(1.0, float(p.get("cutoff", 40)))
        mask = frequency_domain.ideal_lowpass_filter(img.shape, cutoff)
        result = frequency_domain.apply_frequency_filter(img, mask)
        if p.get("return_mask"):
            meta["mask_data_url"] = _encode_data_url((mask * 255).astype(np.uint8))["data_url"]
        meta["filter_formula"] = "H(u,v) = 1 if D(u,v) <= D0 else 0"
    elif op == "ihpf":
        cutoff = max(1.0, float(p.get("cutoff", 40)))
        mask = frequency_domain.ideal_highpass_filter(img.shape, cutoff)
        result = frequency_domain.apply_frequency_filter(img, mask)
        if p.get("return_mask"):
            meta["mask_data_url"] = _encode_data_url((mask * 255).astype(np.uint8))["data_url"]
        meta["filter_formula"] = "H(u,v) = 0 if D(u,v) <= D0 else 1"
    elif op == "bhpf":
        cutoff = max(1.0, float(p.get("cutoff", 50)))
        order = max(1, int(p.get("order", 2)))
        mask = frequency_domain.butterworth_highpass_filter(img.shape, cutoff, order=order)
        result = frequency_domain.apply_frequency_filter(img, mask)
        if p.get("return_mask"):
            meta["mask_data_url"] = _encode_data_url((mask * 255).astype(np.uint8))["data_url"]
        meta["filter_formula"] = f"H(u,v) = 1 / (1 + (D0 / D(u,v))^(2*{order}))"
    elif op == "ghpf":
        cutoff = max(1.0, float(p.get("cutoff", 50)))
        mask = frequency_domain.gaussian_highpass_filter(img.shape, cutoff)
        result = frequency_domain.apply_frequency_filter(img, mask)
        if p.get("return_mask"):
            meta["mask_data_url"] = _encode_data_url((mask * 255).astype(np.uint8))["data_url"]
        meta["filter_formula"] = "H(u,v) = 1 - exp(-D(u,v)^2 / (2*D0^2))"
    elif op == "highpass_threshold":
        cutoff = max(1.0, float(p.get("cutoff", 50)))
        order = max(1, int(p.get("order", 4)))
        threshold = int(np.clip(int(p.get("threshold", 127)), 0, 255))
        hp_img, thresh_img = frequency_domain.highpass_with_threshold(
            img, cutoff=cutoff, order=order, threshold=threshold
        )
        result = thresh_img
        if p.get("return_mask"):
            meta["mask_data_url"] = _encode_data_url(hp_img)["data_url"]
        meta["filter_formula"] = f"BHPF(D0={cutoff}, n={order}) -> Binary Threshold({threshold})"

    # --- Chapter 5: Noise Models & Restoration ---
    elif op == "gaussian_noise":
        result = noise_models.add_gaussian_noise(
            img, mean=float(p.get("mean", 0.0)), sigma=max(0.0, float(p.get("sigma", 20.0))), seed=p.get("seed")
        )
        meta["noise_estimate"] = noise_models.estimate_gaussian_parameters(_ensure_gray(result))
    elif op == "uniform_noise":
        low = float(p.get("low", -20.0))
        high = float(p.get("high", 20.0))
        result = noise_models.add_uniform_noise(img, low=min(low, high), high=max(low, high), seed=p.get("seed"))
    elif op == "speckle_noise":
        result = noise_models.add_speckle_noise(img, sigma=max(0.0, float(p.get("sigma", 0.1))), seed=p.get("seed"))
    elif op == "impulse_noise":
        p_val = float(np.clip(float(p.get("p", 0.02)), 0.0, 0.5))
        q_val = float(np.clip(float(p.get("q", 0.02)), 0.0, 1.0 - p_val))
        result = noise_models.add_salt_and_pepper_noise(img, p=p_val, q=q_val, seed=p.get("seed"))
    elif op == "random_impulse_noise":
        prob = float(np.clip(float(p.get("prob", 0.05)), 0.0, 1.0))
        result = noise_models.add_random_valued_impulse_noise(img, prob=prob, seed=p.get("seed"))
    elif op == "manual_gaussian_blur":
        work_img, shrunk = _downscale_if_needed(img, MAX_SLOW_OP_DIM)
        size = int(p.get("size", 3))
        if size % 2 == 0:
            size += 1
        result = restoration.manual_gaussian_blur(work_img, size=max(3, min(7, size)), sigma=max(0.1, float(p.get("sigma", 1.0))))
        if shrunk:
            extra_note = f"Downscaled to max {MAX_SLOW_OP_DIM}px for manual NumPy Gaussian convolution."
    elif op == "arithmetic_mean":
        work_img, shrunk = _downscale_if_needed(img, MAX_SLOW_OP_DIM)
        size = int(p.get("size", 3))
        if size % 2 == 0:
            size += 1
        result = restoration.arithmetic_mean_filter(work_img, size=max(3, min(7, size)))
        if shrunk:
            extra_note = f"Downscaled to max {MAX_SLOW_OP_DIM}px for manual NumPy restoration filter."
    elif op == "geometric_mean":
        work_img, shrunk = _downscale_if_needed(img, MAX_SLOW_OP_DIM)
        size = int(p.get("size", 3))
        if size % 2 == 0:
            size += 1
        result = restoration.geometric_mean_filter(work_img, size=max(3, min(7, size)))
        if shrunk:
            extra_note = f"Downscaled to max {MAX_SLOW_OP_DIM}px for manual NumPy restoration filter."
    elif op == "harmonic_mean":
        work_img, shrunk = _downscale_if_needed(img, MAX_SLOW_OP_DIM)
        size = int(p.get("size", 3))
        if size % 2 == 0:
            size += 1
        result = restoration.harmonic_mean_filter(work_img, size=max(3, min(7, size)))
        if shrunk:
            extra_note = f"Downscaled to max {MAX_SLOW_OP_DIM}px for manual NumPy restoration filter."
    elif op == "contraharmonic_mean":
        work_img, shrunk = _downscale_if_needed(img, MAX_SLOW_OP_DIM)
        size = int(p.get("size", 3))
        if size % 2 == 0:
            size += 1
        result = restoration.contraharmonic_mean_filter(
            work_img, size=max(3, min(7, size)), q=float(p.get("q", 1.5))
        )
        if shrunk:
            extra_note = f"Downscaled to max {MAX_SLOW_OP_DIM}px for manual NumPy restoration filter."
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported operation: '{op}'")

    return result, meta, extra_note


# ---------------------------------------------------------------------------
# Routes (mounted under both /api and /studio-api for Vercel compatibility)
# ---------------------------------------------------------------------------

api_router = APIRouter()


@api_router.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Mini Photo Shop Web Studio API",
        "presets": list(creative_effects.PRESET_NAMES),
        "curve_presets": list(CURVE_PRESETS.keys()),
        "hsl_colors": ["All", "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"],
        "runtime": "vercel" if os.environ.get("VERCEL") else "local",
    }


@api_router.get("/curriculum")
def get_curriculum() -> Dict[str, Any]:
    if CURRICULUM_PATH.is_file():
        return json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    return {"chapters": []}


@api_router.post("/properties")
def analyze_image(payload: ImagePayload) -> Dict[str, Any]:
    img = _decode_image(payload.image)
    props = image_properties.get_image_properties(img)
    hist_bundle = _compute_histogram_bundle(img)
    gray = _ensure_gray(img)
    return {
        "properties": props,
        "histogram": hist_bundle,
        "noise_estimates": {
            "gaussian": noise_models.estimate_gaussian_parameters(gray),
            "rayleigh": noise_models.estimate_rayleigh_scale(gray),
        },
    }


@api_router.post("/process")
def process_image(req: ProcessRequest) -> Dict[str, Any]:
    img = _decode_image(req.image)
    try:
        result, meta, op_note = _run_operation(img, req.operation, req.params)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc

    encoded = _encode_data_url(result)
    props = image_properties.get_image_properties(result)
    hist_bundle = _compute_histogram_bundle(result)

    metrics = None
    if req.original_image:
        try:
            orig = _decode_image(req.original_image)
            orig_gray = _ensure_gray(orig)
            res_gray = _ensure_gray(result)
            if orig_gray.shape == res_gray.shape:
                metrics = {
                    "mse": _safe_float_metric(quality_metrics.calculate_mse(orig_gray, res_gray)),
                    "snr_db": _safe_float_metric(quality_metrics.calculate_snr(orig_gray, res_gray)),
                }
        except Exception:
            metrics = None

    notes = [n for n in (op_note, encoded.get("note")) if n]
    return {
        "image": encoded["data_url"],
        "format": encoded["format"],
        "byte_size": encoded["byte_size"],
        "properties": props,
        "histogram": hist_bundle,
        "metrics": metrics,
        "meta": meta,
        "note": " ".join(notes) if notes else None,
    }


@api_router.post("/metrics")
def compute_metrics(req: MetricsRequest) -> Dict[str, Any]:
    orig = _decode_image(req.original)
    proc = _decode_image(req.processed)
    orig_g = _ensure_gray(orig)
    proc_g = _ensure_gray(proc)
    if orig_g.shape != proc_g.shape:
        raise HTTPException(
            status_code=400,
            detail=f"Shape mismatch: original {orig_g.shape[1]}x{orig_g.shape[0]} vs processed {proc_g.shape[1]}x{proc_g.shape[0]}.",
        )
    return {
        "mse": _safe_float_metric(quality_metrics.calculate_mse(orig_g, proc_g)),
        "snr_db": _safe_float_metric(quality_metrics.calculate_snr(orig_g, proc_g)),
    }


@api_router.post("/export")
def export_image(req: ExportRequest) -> Dict[str, Any]:
    img = _decode_image(req.image)
    if req.width and req.height:
        w = int(np.clip(req.width, 1, 3000))
        h = int(np.clip(req.height, 1, 3000))
        img = geometric.resize_image(img, w, h, method="bicubic")
    encoded = _encode_data_url(img, fmt=req.format, quality=req.quality)
    return {
        "image": encoded["data_url"],
        "format": encoded["format"],
        "byte_size": encoded["byte_size"],
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
    }


app.include_router(api_router, prefix="/api")
app.include_router(api_router, prefix="/studio-api")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    body: Dict[str, Any] = {"detail": exc.detail}
    if exc.status_code == 404:
        body["path"] = request.url.path
        body["method"] = request.method
    return JSONResponse(status_code=exc.status_code, content=body)


# Serve static frontend locally and as a fallback on Vercel.
if PUBLIC_DIR.is_dir():
    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
