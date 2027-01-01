import math
import cv2
import numpy as np

from app.core import detail_and_perspective


ASPECT_RATIOS = {
    "Freeform": None,
    "1:1": 1.0,
    "4:3": 4.0 / 3.0,
    "3:2": 3.0 / 2.0,
    "16:9": 16.0 / 9.0,
}


def create_blank_image(width, height, color=(255, 255, 255), channels=3):
    """Create a new blank uint8 image (1=grayscale, 3=BGR, 4=BGRA)."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError("Width and height must be positive.")
    if channels == 1:
        val = int(color[0] if isinstance(color, (tuple, list)) else color)
        return np.full((h, w), np.clip(val, 0, 255), dtype=np.uint8)
    if channels == 3:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = tuple(int(np.clip(c, 0, 255)) for c in color[:3])
        return img
    if channels == 4:
        img = np.zeros((h, w, 4), dtype=np.uint8)
        rgba = tuple(int(np.clip(c, 0, 255)) for c in (list(color) + [255])[:4])
        img[:, :] = rgba
        return img
    raise ValueError("Channels must be 1, 3, or 4.")


def compute_aspect_crop_rect(img_w, img_h, x, y, w, h, aspect_ratio=None):
    """Clamp and optionally enforce an aspect ratio on a crop rectangle."""
    x = max(0.0, min(float(img_w - 1), float(x)))
    y = max(0.0, min(float(img_h - 1), float(y)))
    w = max(1.0, min(float(img_w) - x, float(w)))
    h = max(1.0, min(float(img_h) - y, float(h)))

    if aspect_ratio is not None and aspect_ratio > 0:
        if w / h > aspect_ratio:
            w = h * aspect_ratio
        else:
            h = w / aspect_ratio
        if x + w > img_w:
            w = float(img_w) - x
            h = w / aspect_ratio
        if y + h > img_h:
            h = float(img_h) - y
            w = h * aspect_ratio

    ix = int(round(x))
    iy = int(round(y))
    iw = max(1, min(img_w - ix, int(round(w))))
    ih = max(1, min(img_h - iy, int(round(h))))
    return ix, iy, iw, ih


def _match_color(image, color):
    if image.ndim == 2:
        if isinstance(color, (tuple, list)):
            return int(round(sum(color[:3]) / min(3, len(color))))
        return int(color)
    if image.shape[2] == 4:
        if len(color) == 4:
            return tuple(int(c) for c in color)
        return (int(color[0]), int(color[1]), int(color[2]), 255)
    return tuple(int(c) for c in color[:3])


def _resample_polyline(points, step=1.0):
    """Interpolate dense points along a polyline so brush strokes never gap."""
    if not points:
        return []
    if len(points) == 1:
        return [(float(points[0][0]), float(points[0][1]))]
    out = []
    step = max(1.0, float(step))
    for i in range(len(points) - 1):
        x0, y0 = float(points[i][0]), float(points[i][1])
        x1, y1 = float(points[i + 1][0]), float(points[i + 1][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(n):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    out.append((float(points[-1][0]), float(points[-1][1])))
    return out


def _brush_stamp_mask(radius, hardness=1.0):
    """Create a normalized [0, 1] circular brush alpha mask with adjustable hardness."""
    r = max(1, int(round(radius)))
    size = r * 2 + 1
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    dist = np.sqrt(x * x + y * y).astype(np.float32) / float(r)
    h = float(np.clip(hardness, 0.0, 1.0))
    if h >= 0.99:
        return (dist <= 1.0).astype(np.float32)
    inner = h
    denom = max(1e-4, 1.0 - inner)
    alpha = np.clip((1.0 - dist) / denom, 0.0, 1.0)
    # Smoothstep falloff for natural feathered edges
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    return alpha.astype(np.float32)


def _stamp_alpha_field(shape, points, size, hardness):
    """Accumulate max brush stamp alpha over the image plane for clean, non-overdarkened strokes."""
    h, w = shape[:2]
    radius = max(1, int(round(size / 2.0)))
    stamp = _brush_stamp_mask(radius, hardness)
    field = np.zeros((h, w), dtype=np.float32)
    step = max(1.0, radius * 0.25)
    for px, py in _resample_polyline(points, step=step):
        cx, cy = int(round(px)), int(round(py))
        x0, y0 = cx - radius, cy - radius
        x1, y1 = cx + radius + 1, cy + radius + 1
        ix0, iy0 = max(0, x0), max(0, y0)
        ix1, iy1 = min(w, x1), min(h, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        sx0, sy0 = ix0 - x0, iy0 - y0
        sx1, sy1 = sx0 + (ix1 - ix0), sy0 + (iy1 - iy0)
        region = field[iy0:iy1, ix0:ix1]
        np.maximum(region, stamp[sy0:sy1, sx0:sx1], out=region)
    return field


def _blend_alpha_field(base, overlay, alpha_field, selection_mask=None):
    alpha = alpha_field
    if selection_mask is not None and selection_mask.shape[:2] == base.shape[:2]:
        alpha = alpha * (selection_mask.astype(np.float32) / 255.0)
    if base.ndim == 3:
        alpha = alpha[:, :, np.newaxis]
    out = base.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def draw_brush_stroke(image, points, color=(0, 0, 0), size=10, hardness=0.8, opacity=1.0, mask=None):
    """Paint a smooth brush stroke with adjustable size, hardness, and opacity."""
    if image is None:
        raise ValueError("No image provided.")
    if not points:
        return image.copy()
    alpha = _stamp_alpha_field(image.shape, points, max(1, int(size)), hardness)
    alpha *= float(np.clip(opacity, 0.0, 1.0))
    fill = np.empty_like(image)
    fill[:, :] = _match_color(image, color)
    return _blend_alpha_field(image, fill, alpha, selection_mask=mask)


def draw_pencil_stroke(image, points, color=(0, 0, 0), size=2, mask=None):
    """Draw a crisp hard-edged pencil stroke."""
    if image is None:
        raise ValueError("No image provided.")
    if not points:
        return image.copy()
    out = image.copy()
    col = _match_color(image, color)
    thick = max(1, int(size))
    if len(points) == 1:
        px, py = int(round(points[0][0])), int(round(points[0][1]))
        cv2.circle(out, (px, py), max(0, thick // 2), col, -1)
    else:
        pts = np.array([[int(round(x)), int(round(y))] for x, y in points], dtype=np.int32)
        cv2.polylines(out, [pts], False, col, thick, lineType=cv2.LINE_8)
    if mask is not None and mask.shape[:2] == image.shape[:2]:
        m = (mask > 0)
        if image.ndim == 3:
            m = m[:, :, np.newaxis]
        out = np.where(m, out, image)
    return out


def erase_stroke(image, points, color=(255, 255, 255), size=15, hardness=1.0, mask=None):
    """Erase pixels along stroke to background color (or transparent alpha for BGRA)."""
    if image is None:
        raise ValueError("No image provided.")
    if image.ndim == 3 and image.shape[2] == 4:
        alpha_field = _stamp_alpha_field(image.shape, points, max(1, int(size)), hardness)
        if mask is not None and mask.shape[:2] == image.shape[:2]:
            alpha_field = alpha_field * (mask.astype(np.float32) / 255.0)
        out = image.copy()
        new_a = out[:, :, 3].astype(np.float32) * (1.0 - alpha_field)
        out[:, :, 3] = np.clip(np.round(new_a), 0, 255).astype(np.uint8)
        return out
    return draw_brush_stroke(image, points, color=color, size=size, hardness=hardness, opacity=1.0, mask=mask)


def flood_fill(image, x, y, color, tolerance=20, mask=None):
    """Flood-fill a contiguous region starting at (x, y) within color tolerance."""
    if image is None:
        raise ValueError("No image provided.")
    h, w = image.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    if not (0 <= ix < w and 0 <= iy < h):
        raise ValueError("Seed point is outside image bounds.")

    tol = max(0, min(255, int(tolerance)))
    work = image.copy()
    if work.ndim == 3 and work.shape[2] == 4:
        bgr = cv2.cvtColor(work, cv2.COLOR_BGRA2BGR)
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        col = tuple(int(c) for c in color[:3])
        cv2.floodFill(
            bgr, ff_mask, (ix, iy), col,
            loDiff=(tol, tol, tol), upDiff=(tol, tol, tol),
            flags=4 | cv2.FLOODFILL_FIXED_RANGE,
        )
        work[:, :, :3] = bgr
        filled = ff_mask[1:-1, 1:-1] > 0
        work[filled, 3] = 255
    else:
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        col = _match_color(work, color)
        diff = tol if work.ndim == 2 else (tol, tol, tol)
        cv2.floodFill(
            work, ff_mask, (ix, iy), col,
            loDiff=diff, upDiff=diff,
            flags=4 | cv2.FLOODFILL_FIXED_RANGE,
        )
    if mask is not None and mask.shape[:2] == image.shape[:2]:
        m = mask > 0
        if image.ndim == 3:
            m = m[:, :, np.newaxis]
        work = np.where(m, work, image)
    return work


def draw_gradient(image, start_pt, end_pt, start_color, end_color, opacity=1.0, mask=None):
    """Render a linear gradient from start_pt to end_pt across the image (or selection)."""
    if image is None:
        raise ValueError("No image provided.")
    h, w = image.shape[:2]
    x0, y0 = float(start_pt[0]), float(start_pt[1])
    x1, y1 = float(end_pt[0]), float(end_pt[1])
    dx, dy = x1 - x0, y1 - y0
    denom = dx * dx + dy * dy
    if denom < 1e-6:
        return image.copy()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)

    c0 = _match_color(image, start_color)
    c1 = _match_color(image, end_color)
    if image.ndim == 2:
        grad = c0 * (1.0 - t) + c1 * t
    else:
        c0_arr = np.array(c0, dtype=np.float32).reshape(1, 1, -1)
        c1_arr = np.array(c1, dtype=np.float32).reshape(1, 1, -1)
        grad = c0_arr * (1.0 - t[:, :, np.newaxis]) + c1_arr * t[:, :, np.newaxis]

    alpha = np.full((h, w), float(np.clip(opacity, 0.0, 1.0)), dtype=np.float32)
    return _blend_alpha_field(image, np.clip(grad, 0, 255), alpha, selection_mask=mask)


def draw_text(image, text, pos, font_scale=1.0, color=(255, 255, 255), thickness=2, mask=None):
    """Draw anti-aliased text onto the image at pos=(x, y)."""
    if image is None:
        raise ValueError("No image provided.")
    if not text:
        return image.copy()
    out = image.copy()
    col = _match_color(image, color)
    px, py = int(round(pos[0])), int(round(pos[1]))
    cv2.putText(
        out,
        str(text),
        (px, py),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.2, float(font_scale)),
        col,
        max(1, int(thickness)),
        cv2.LINE_AA,
    )
    if mask is not None and mask.shape[:2] == image.shape[:2]:
        m = mask > 0
        if image.ndim == 3:
            m = m[:, :, np.newaxis]
        out = np.where(m, out, image)
    return out


def draw_shape(image, shape_type, pt1, pt2, color=(255, 255, 255), thickness=2, filled=False, mask=None):
    """Draw rectangle, ellipse, line, or arrow onto the image."""
    if image is None:
        raise ValueError("No image provided.")
    out = image.copy()
    col = _match_color(image, color)
    p1 = (int(round(pt1[0])), int(round(pt1[1])))
    p2 = (int(round(pt2[0])), int(round(pt2[1])))
    t = -1 if filled and shape_type in ("rectangle", "ellipse") else max(1, int(thickness))

    st = shape_type.lower()
    if st == "rectangle":
        cv2.rectangle(out, p1, p2, col, t, cv2.LINE_AA)
    elif st == "ellipse":
        cx = int(round((p1[0] + p2[0]) / 2.0))
        cy = int(round((p1[1] + p2[1]) / 2.0))
        rx = max(1, int(round(abs(p2[0] - p1[0]) / 2.0)))
        ry = max(1, int(round(abs(p2[1] - p1[1]) / 2.0)))
        cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, col, t, cv2.LINE_AA)
    elif st == "line":
        cv2.line(out, p1, p2, col, max(1, int(thickness)), cv2.LINE_AA)
    elif st == "arrow":
        cv2.arrowedLine(out, p1, p2, col, max(1, int(thickness)), cv2.LINE_AA, tipLength=0.05)
    else:
        raise ValueError(f"Unsupported shape type '{shape_type}'.")

    if mask is not None and mask.shape[:2] == image.shape[:2]:
        m = mask > 0
        if image.ndim == 3:
            m = m[:, :, np.newaxis]
        out = np.where(m, out, image)
    return out


def blur_brush_stroke(image, points, size=24, hardness=0.5, strength=15, mask=None):
    """Apply localized Gaussian blur strictly under the brush stroke."""
    if image is None:
        raise ValueError("No image provided.")
    if not points:
        return image.copy()
    k = max(3, int(strength) | 1)
    blurred = cv2.GaussianBlur(image, (k, k), 0)
    alpha = _stamp_alpha_field(image.shape, points, max(1, int(size)), hardness)
    return _blend_alpha_field(image, blurred, alpha, selection_mask=mask)


def sharpen_brush_stroke(image, points, size=24, hardness=0.5, strength=1.2, mask=None):
    """Apply localized unsharp mask sharpening strictly under the brush stroke."""
    if image is None:
        raise ValueError("No image provided.")
    if not points:
        return image.copy()
    sharpened = detail_and_perspective.unsharp_mask(image, amount=max(0.1, float(strength)), radius=1.2)
    alpha = _stamp_alpha_field(image.shape, points, max(1, int(size)), hardness)
    return _blend_alpha_field(image, sharpened, alpha, selection_mask=mask)


def clone_stamp_stroke(image, dst_points, src_origin, dst_origin, size=24, hardness=0.5, mask=None):
    """Clone pixels from offset (src_origin - dst_origin) onto the stroke path."""
    if image is None:
        raise ValueError("No image provided.")
    if not dst_points:
        return image.copy()
    dx = int(round(src_origin[0] - dst_origin[0]))
    dy = int(round(src_origin[1] - dst_origin[1]))
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    shifted = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    alpha = _stamp_alpha_field(image.shape, dst_points, max(1, int(size)), hardness)
    return _blend_alpha_field(image, shifted, alpha, selection_mask=mask)


def heal_stroke(image, points, size=18, method="telea", radius=5, mask=None):
    """Build a stroke mask and heal blemishes using OpenCV inpainting (reuses spot_heal)."""
    if image is None:
        raise ValueError("No image provided.")
    if not points:
        return image.copy()
    stroke_alpha = _stamp_alpha_field(image.shape, points, max(3, int(size)), hardness=1.0)
    inpaint_mask = np.where(stroke_alpha > 0.1, 255, 0).astype(np.uint8)
    if mask is not None and mask.shape[:2] == image.shape[:2]:
        inpaint_mask = cv2.bitwise_and(inpaint_mask, mask.astype(np.uint8))
    if not np.any(inpaint_mask > 0):
        return image.copy()
    # cv2.inpaint supports 1-channel or 3-channel images
    if image.ndim == 3 and image.shape[2] == 4:
        healed_bgr = detail_and_perspective.spot_heal(image[:, :, :3], inpaint_mask, method=method, radius=radius)
        out = image.copy()
        out[:, :, :3] = healed_bgr
        return out
    return detail_and_perspective.spot_heal(image, inpaint_mask, method=method, radius=radius)
