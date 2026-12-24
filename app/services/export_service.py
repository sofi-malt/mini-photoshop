import os
from typing import Any, Dict, List, Optional
import cv2
import numpy as np


SUPPORTED_EXPORT_FORMATS = {".png", ".jpg", ".jpeg", ".bmp"}


def export_image(
    file_path: str,
    image: np.ndarray,
    jpeg_quality: int = 95,
    original_file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Export an image to PNG, JPEG, or BMP and return file size comparison."""
    if image is None:
        raise ValueError("No image to export.")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format '{ext}'. Use PNG, JPG, JPEG, or BMP."
        )

    if not 1 <= int(jpeg_quality) <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")

    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]

    success = cv2.imwrite(file_path, image, params)
    if not success:
        raise ValueError(f"Failed to save image to '{file_path}'.")

    exported_bytes = os.path.getsize(file_path)
    original_bytes = (
        os.path.getsize(original_file_path)
        if original_file_path and os.path.isfile(original_file_path)
        else image.nbytes
    )

    return {
        "file_path": file_path,
        "format": ext.lstrip(".").upper(),
        "original_size_bytes": original_bytes,
        "exported_size_bytes": exported_bytes,
        "size_difference_bytes": exported_bytes - original_bytes,
    }


def export_processing_report(
    report_path: str,
    image_properties: Dict[str, Any],
    history_summary: List[Dict[str, Any]],
    export_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Export a text/markdown processing report including operation history."""
    parent = os.path.dirname(report_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    lines = [
        "# Mini Photo Shop - Image Processing Report",
        "",
        "## Image Properties",
    ]
    for key, value in image_properties.items():
        lines.append(f"- **{key}**: {value}")

    lines.extend(["", "## Processing History"])
    if not history_summary:
        lines.append("- No operations recorded.")
    else:
        for item in history_summary:
            marker = " (current)" if item.get("active") else ""
            params = item.get("parameters") or {}
            lines.append(
                f"- Step {item['step']}: {item['operation']} | params={params}{marker}"
            )

    if export_info:
        lines.extend(["", "## Export Summary"])
        for key, value in export_info.items():
            lines.append(f"- **{key}**: {value}")

    content = "\n".join(lines) + "\n"
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(content)

    return report_path
