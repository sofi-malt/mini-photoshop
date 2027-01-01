import math
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core import drawing, selection


RULER_SIZE = 22
HANDLE_PX = 8
SUPPORTED_DROP_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class _RulerBar(QWidget):
    """Lightweight horizontal or vertical pixel ruler widget."""

    def __init__(self, orientation, canvas):
        super().__init__(canvas)
        self._orientation = orientation
        self._canvas = canvas
        self.hide()

    def paintEvent(self, event):
        c = self._canvas
        p = QPainter(self)
        bg = QColor("#16191E" if c._is_dark else "#E2E8F0")
        fg = QColor("#94A3B8" if c._is_dark else "#334155")
        border = QColor("#2B313C" if c._is_dark else "#CBD5E1")
        p.fillRect(self.rect(), bg)

        step = 50
        if c._zoom < 0.5:
            step = 200
        elif c._zoom < 1.0:
            step = 100
        elif c._zoom > 3.0:
            step = 20

        tl_scene = c.mapToScene(0, 0)
        br_scene = c.mapToScene(c.viewport().width(), c.viewport().height())
        p.setFont(QFont("Segoe UI", 7))

        if self._orientation == Qt.Horizontal:
            p.setPen(QPen(border, 1))
            p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
            p.setPen(fg)
            start_x = int(math.floor(tl_scene.x() / step) * step)
            for sx in range(start_x, int(br_scene.x()) + step, step):
                vx = c.mapFromScene(sx, 0).x() + RULER_SIZE
                if RULER_SIZE <= vx <= self.width():
                    p.drawLine(vx, self.height() - 8, vx, self.height() - 1)
                    p.drawText(vx + 2, 11, str(sx))
        else:
            p.setPen(QPen(border, 1))
            p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
            p.setPen(fg)
            start_y = int(math.floor(tl_scene.y() / step) * step)
            for sy in range(start_y, int(br_scene.y()) + step, step):
                vy = c.mapFromScene(0, sy).y() + RULER_SIZE
                if RULER_SIZE <= vy <= self.height():
                    p.drawLine(self.width() - 8, vy, self.width() - 1, vy)
                    p.save()
                    p.translate(10, vy - 2)
                    p.rotate(-90)
                    p.drawText(0, 0, str(sy))
                    p.restore()
        p.end()


class ImageCanvas(QGraphicsView):
    """Full interactive QGraphicsView canvas supporting navigation, overlays,
    drag-and-drop, interactive crop handles, selections, drawing, and retouching."""

    zoom_changed = Signal(float)
    crop_selected = Signal(int, int, int, int)
    crop_changed = Signal(int, int, int, int)
    open_requested = Signal()
    file_dropped = Signal(str)
    selection_updated = Signal(object)
    stroke_completed = Signal(str, list, dict)
    shape_completed = Signal(str, tuple, tuple, dict)
    point_clicked = Signal(str, int, int)
    cursor_moved = Signal(int, int)
    clone_source_set = Signal(int, int)
    context_action = Signal(str)

    DRAW_STROKE_TOOLS = {"brush", "pencil", "eraser", "heal", "clone", "blur_brush", "sharpen_brush"}
    SHAPE_TOOLS = {"rect", "ellipse", "line", "arrow", "gradient"}
    SELECTION_TOOLS = {"select_rect", "select_ellipse", "select_freehand", "select_color", "move_selection"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QColor("#0D0F12"))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        self._zoom = 1.0
        self._tool = "move"
        self._image_w = 0
        self._image_h = 0
        self._has_alpha = False
        self._is_dark = True

        # Visual overlays
        self._show_grid = False
        self._grid_size = 32
        self._show_rulers = False
        self._show_guides = True
        self._guides_h = []  # scene y coords
        self._guides_v = []  # scene x coords

        # Crop state
        self._crop_rect = None  # QRectF in scene coords
        self._crop_aspect = None
        self._crop_drag_mode = None
        self._drag_start_scene = QPointF()
        self._crop_orig_rect = None

        # Selection state
        self._selection_mask = None
        self._sel_bbox = None  # QRectF
        self._sel_drag_rect = None
        self._sel_drag_mode = None
        self._sel_orig_bbox = None
        self._freehand_pts = []

        # Drawing & retouching state
        self._brush_size = 16
        self._brush_color = QColor(40, 140, 255)
        self._secondary_color = QColor(255, 255, 255)
        self._stroke_pts = []
        self._shape_start = None
        self._shape_end = None
        self._hover_scene = None
        self._clone_source = None  # (x, y)
        self._is_dragging = False
        self._space_panning = False

        # Empty-state card
        self._empty_card = QFrame(self)
        self._empty_card.setStyleSheet(
            "QFrame { background-color: #16191E; border: 1px dashed #2B313C; border-radius: 12px; }"
        )
        card_layout = QVBoxLayout(self._empty_card)
        card_layout.setContentsMargins(28, 24, 28, 24)
        card_layout.setSpacing(10)

        self._empty_title = QLabel("No image loaded")
        self._empty_title.setAlignment(Qt.AlignCenter)
        self._empty_title.setStyleSheet("font-size: 16px; font-weight: 600; border: none;")
        self._empty_subtitle = QLabel("Drag & drop or click Open Image (PNG, JPG, BMP)")
        self._empty_subtitle.setAlignment(Qt.AlignCenter)
        self._empty_subtitle.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        open_btn = QPushButton("Open Image")
        open_btn.setProperty("variant", "primary")
        open_btn.clicked.connect(self.open_requested.emit)

        card_layout.addWidget(self._empty_title)
        card_layout.addWidget(self._empty_subtitle)
        card_layout.addWidget(open_btn, alignment=Qt.AlignCenter)
        self._empty_card.adjustSize()

        self._checker_brush = self._build_checker_brush()
        self._top_ruler = _RulerBar(Qt.Horizontal, self)
        self._left_ruler = _RulerBar(Qt.Vertical, self)

    def _build_checker_brush(self):
        tile = QPixmap(16, 16)
        tile.fill(QColor("#CCCCCC"))
        p = QPainter(tile)
        p.fillRect(0, 0, 8, 8, QColor("#FFFFFF"))
        p.fillRect(8, 8, 8, 8, QColor("#FFFFFF"))
        p.end()
        return QBrush(tile)

    def set_theme(self, theme: str):
        self._is_dark = str(theme).lower() != "light"
        self.setBackgroundBrush(QColor("#0D0F12" if self._is_dark else "#DCE2EA"))
        if self._is_dark:
            self._empty_card.setStyleSheet(
                "QFrame { background-color: #16191E; border: 1px dashed #2B313C; border-radius: 12px; }"
            )
            self._empty_title.setStyleSheet("font-size: 16px; font-weight: 600; border: none; color: #E2E8F0;")
            self._empty_subtitle.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        else:
            self._empty_card.setStyleSheet(
                "QFrame { background-color: #FFFFFF; border: 1px dashed #CBD5E1; border-radius: 12px; }"
            )
            self._empty_title.setStyleSheet("font-size: 16px; font-weight: 600; border: none; color: #0F172A;")
            self._empty_subtitle.setStyleSheet("color: #475569; font-size: 12px; border: none;")
        self.viewport().update()

    # ------------------------------------------------------------------
    # Image & Overlay API
    # ------------------------------------------------------------------
    def _center_empty_card(self):
        if self._empty_card.isVisible():
            x = (self.width() - self._empty_card.width()) // 2
            y = (self.height() - self._empty_card.height()) // 2
            self._empty_card.move(max(0, x), max(0, y))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._center_empty_card()
        self._layout_rulers()

    def _layout_rulers(self):
        if self._show_rulers:
            self._top_ruler.setGeometry(0, 0, self.width(), RULER_SIZE)
            self._left_ruler.setGeometry(0, 0, RULER_SIZE, self.height())
            self._top_ruler.show()
            self._left_ruler.show()
            self._top_ruler.raise_()
            self._left_ruler.raise_()
            self._top_ruler.update()
            self._left_ruler.update()
        else:
            self._top_ruler.hide()
            self._left_ruler.hide()

    def set_image(self, image):
        if image is None:
            self._pixmap_item.setPixmap(QPixmap())
            self._image_w = 0
            self._image_h = 0
            self._has_alpha = False
            self._crop_rect = None
            self._selection_mask = None
            self._sel_bbox = None
            self._scene.setSceneRect(QRectF())
            self._empty_card.show()
            self._center_empty_card()
            self.viewport().update()
            return

        self._empty_card.hide()
        if image.ndim == 2:
            arr = np.ascontiguousarray(image)
            h, w = arr.shape
            self._has_alpha = False
            qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
        elif image.shape[2] == 4:
            rgba = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
            h, w, ch = rgba.shape
            self._has_alpha = True
            qimg = QImage(rgba.data, w, h, ch * w, QImage.Format_RGBA8888).copy()
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            h, w, ch = rgb.shape
            self._has_alpha = False
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()

        self._image_w = w
        self._image_h = h
        pixmap = QPixmap.fromImage(qimg)
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        if self._crop_rect is not None:
            self._crop_rect = self._crop_rect.intersected(QRectF(0, 0, w, h))
            if self._crop_rect.isEmpty():
                self._crop_rect = None
        self.viewport().update()

    def set_tool(self, tool_name: str):
        self._tool = tool_name
        self._stroke_pts = []
        self._shape_start = None
        self._shape_end = None
        self._freehand_pts = []
        self._sel_drag_rect = None
        self._is_dragging = False

        if tool_name == "move":
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
            if tool_name == "crop":
                self.setCursor(Qt.CrossCursor)
                if self._image_w > 0 and self._crop_rect is None:
                    self._init_default_crop_rect()
            elif tool_name in self.DRAW_STROKE_TOOLS:
                self.setCursor(Qt.BlankCursor)
            else:
                self.setCursor(Qt.CrossCursor)
        self.viewport().update()

    def set_brush_options(self, size: int, color_bgr, secondary_bgr=None):
        self._brush_size = max(1, int(size))
        self._brush_color = QColor(int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        if secondary_bgr is not None:
            self._secondary_color = QColor(int(secondary_bgr[2]), int(secondary_bgr[1]), int(secondary_bgr[0]))
        self.viewport().update()

    def set_crop_aspect_ratio(self, ratio):
        self._crop_aspect = ratio
        if self._crop_rect is not None and self._image_w > 0:
            r = self._crop_rect
            cx, cy, cw, ch = drawing.compute_aspect_crop_rect(
                self._image_w, self._image_h, r.x(), r.y(), r.width(), r.height(), ratio
            )
            self._crop_rect = QRectF(cx, cy, cw, ch)
            self.crop_changed.emit(cx, cy, cw, ch)
            self.viewport().update()

    def _init_default_crop_rect(self):
        margin_x = int(self._image_w * 0.1)
        margin_y = int(self._image_h * 0.1)
        w = max(1, self._image_w - 2 * margin_x)
        h = max(1, self._image_h - 2 * margin_y)
        cx, cy, cw, ch = drawing.compute_aspect_crop_rect(
            self._image_w, self._image_h, margin_x, margin_y, w, h, self._crop_aspect
        )
        self._crop_rect = QRectF(cx, cy, cw, ch)
        self.crop_changed.emit(cx, cy, cw, ch)

    def get_crop_rect(self):
        if self._crop_rect is None or self._crop_rect.isEmpty():
            return None
        r = self._crop_rect
        return (int(round(r.x())), int(round(r.y())), max(1, int(round(r.width()))), max(1, int(round(r.height()))))

    def apply_crop(self):
        rect = self.get_crop_rect()
        if rect is None:
            return
        self._crop_rect = None
        self.crop_selected.emit(*rect)
        self.viewport().update()

    def cancel_crop(self):
        self._crop_rect = None
        self.viewport().update()

    def set_selection_mask(self, mask):
        self._selection_mask = mask
        bbox = selection.mask_bounding_box(mask) if mask is not None else None
        self._sel_bbox = QRectF(*bbox) if bbox is not None else None
        self.viewport().update()

    def clear_selection(self):
        self._selection_mask = None
        self._sel_bbox = None
        self._sel_drag_rect = None
        self._freehand_pts = []
        self.selection_updated.emit(None)
        self.viewport().update()

    def set_grid_visible(self, visible: bool):
        self._show_grid = bool(visible)
        self.viewport().update()

    def set_grid_size(self, size: int):
        self._grid_size = max(4, int(size))
        self.viewport().update()

    def set_rulers_visible(self, visible: bool):
        self._show_rulers = bool(visible)
        self.setViewportMargins(RULER_SIZE if visible else 0, RULER_SIZE if visible else 0, 0, 0)
        self._layout_rulers()
        self.viewport().update()

    def set_guides_visible(self, visible: bool):
        self._show_guides = bool(visible)
        self.viewport().update()

    def add_guide(self, orientation: str, position: float):
        if orientation.lower().startswith("h"):
            self._guides_h.append(float(position))
        else:
            self._guides_v.append(float(position))
        self.viewport().update()

    def clear_guides(self):
        self._guides_h.clear()
        self._guides_v.clear()
        self.viewport().update()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def zoom_in(self):
        self._apply_zoom(1.25)

    def zoom_out(self):
        self._apply_zoom(0.8)

    def actual_size(self):
        self.resetTransform()
        self._zoom = 1.0
        self.center_image()
        self.zoom_changed.emit(100.0)

    def center_image(self):
        if self._image_w > 0 and self._image_h > 0:
            self.centerOn(self._image_w / 2.0, self._image_h / 2.0)

    def fit_to_view(self):
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = max(0.01, self.transform().m11())
        self.zoom_changed.emit(self._zoom * 100.0)

    def _apply_zoom(self, factor: float):
        new_zoom = self._zoom * factor
        if new_zoom < 0.05 or new_zoom > 32.0:
            return
        self.scale(factor, factor)
        self._zoom = self.transform().m11()
        self.zoom_changed.emit(self._zoom * 100.0)

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self._apply_zoom(1.15)
        elif event.angleDelta().y() < 0:
            self._apply_zoom(1.0 / 1.15)

    # ------------------------------------------------------------------
    # Drag & Drop Image Files
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith(SUPPORTED_DROP_EXTS):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if local.lower().endswith(SUPPORTED_DROP_EXTS):
                    event.acceptProposedAction()
                    self.file_dropped.emit(local)
                    return
        super().dropEvent(event)

    # ------------------------------------------------------------------
    # Handle Hit-Testing Helpers (Crop & Selection Resize)
    # ------------------------------------------------------------------
    def _rect_handles(self, rect: QRectF):
        cx, cy = rect.center().x(), rect.center().y()
        return {
            "tl": QPointF(rect.left(), rect.top()),
            "tr": QPointF(rect.right(), rect.top()),
            "bl": QPointF(rect.left(), rect.bottom()),
            "br": QPointF(rect.right(), rect.bottom()),
            "t": QPointF(cx, rect.top()),
            "b": QPointF(cx, rect.bottom()),
            "l": QPointF(rect.left(), cy),
            "r": QPointF(rect.right(), cy),
        }

    def _hit_rect_handle(self, rect: QRectF, scene_pt: QPointF):
        if rect is None:
            return None
        tol = max(6.0, (HANDLE_PX + 4) / max(0.1, self._zoom))
        for name, pt in self._rect_handles(rect).items():
            if math.hypot(scene_pt.x() - pt.x(), scene_pt.y() - pt.y()) <= tol:
                return name
        if rect.contains(scene_pt):
            return "move"
        return None

    def _adjust_rect_by_handle(self, orig: QRectF, mode: str, delta: QPointF, enforce_aspect=None) -> QRectF:
        r = QRectF(orig)
        if mode == "move":
            r.translate(delta)
            x = max(0.0, min(self._image_w - r.width(), r.x()))
            y = max(0.0, min(self._image_h - r.height(), r.y()))
            return QRectF(x, y, r.width(), r.height())

        l, t, ri, b = r.left(), r.top(), r.right(), r.bottom()
        if "l" in mode:
            l = min(ri - 4, max(0.0, l + delta.x()))
        if "r" in mode:
            ri = max(l + 4, min(float(self._image_w), ri + delta.x()))
        if "t" in mode:
            t = min(b - 4, max(0.0, t + delta.y()))
        if "b" in mode:
            b = max(t + 4, min(float(self._image_h), b + delta.y()))
        if enforce_aspect is not None and enforce_aspect > 0:
            x, y, w, h = drawing.compute_aspect_crop_rect(
                self._image_w, self._image_h, l, t, ri - l, b - t, enforce_aspect
            )
            return QRectF(x, y, w, h)
        return QRectF(l, t, ri - l, b - t)

    # ------------------------------------------------------------------
    # Mouse Events
    # ------------------------------------------------------------------
    def _clamp_scene_pt(self, pt: QPointF) -> QPointF:
        x = max(0.0, min(float(max(0, self._image_w - 1)), pt.x()))
        y = max(0.0, min(float(max(0, self._image_h - 1)), pt.y()))
        return QPointF(x, y)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton or self._space_panning:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            super().mousePressEvent(event)
            return

        if event.button() == Qt.RightButton:
            self._show_context_menu(event.pos())
            return

        if self._image_w == 0 or event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        scene_pt = self.mapToScene(event.pos())
        clamped = self._clamp_scene_pt(scene_pt)
        self._drag_start_scene = clamped

        if self._tool == "move":
            super().mousePressEvent(event)
            return

        if self._tool == "crop":
            hit = self._hit_rect_handle(self._crop_rect, scene_pt)
            if hit:
                self._crop_drag_mode = hit
                self._crop_orig_rect = QRectF(self._crop_rect)
            else:
                self._crop_drag_mode = "new"
                self._crop_rect = QRectF(clamped, clamped)
            self._is_dragging = True
            self.viewport().update()
            return

        if self._tool == "move_selection" and self._sel_bbox is not None:
            hit = self._hit_rect_handle(self._sel_bbox, scene_pt)
            if hit:
                self._sel_drag_mode = hit
                self._sel_orig_bbox = QRectF(self._sel_bbox)
                self._is_dragging = True
            return

        if self._tool in ("select_rect", "select_ellipse"):
            self._sel_drag_rect = QRectF(clamped, clamped)
            self._is_dragging = True
            self.viewport().update()
            return

        if self._tool == "select_freehand":
            self._freehand_pts = [(clamped.x(), clamped.y())]
            self._is_dragging = True
            self.viewport().update()
            return

        if self._tool in ("select_color", "fill", "text"):
            self.point_clicked.emit(self._tool, int(round(clamped.x())), int(round(clamped.y())))
            return

        if self._tool == "clone" and (event.modifiers() & Qt.AltModifier):
            sx, sy = int(round(clamped.x())), int(round(clamped.y()))
            self._clone_source = (sx, sy)
            self.clone_source_set.emit(sx, sy)
            self.viewport().update()
            return

        if self._tool in self.DRAW_STROKE_TOOLS:
            self._stroke_pts = [(clamped.x(), clamped.y())]
            self._is_dragging = True
            self.viewport().update()
            return

        if self._tool in self.SHAPE_TOOLS:
            self._shape_start = (clamped.x(), clamped.y())
            self._shape_end = (clamped.x(), clamped.y())
            self._is_dragging = True
            self.viewport().update()
            return

    def mouseMoveEvent(self, event):
        scene_pt = self.mapToScene(event.pos())
        self._hover_scene = scene_pt
        if self._image_w > 0:
            self.cursor_moved.emit(int(round(scene_pt.x())), int(round(scene_pt.y())))

        if self._tool == "move" or not self._is_dragging:
            super().mouseMoveEvent(event)
            self.viewport().update()
            return

        clamped = self._clamp_scene_pt(scene_pt)
        delta = clamped - self._drag_start_scene

        if self._tool == "crop":
            if self._crop_drag_mode == "new":
                raw = QRectF(self._drag_start_scene, clamped).normalized()
                x, y, w, h = drawing.compute_aspect_crop_rect(
                    self._image_w, self._image_h, raw.x(), raw.y(), raw.width(), raw.height(), self._crop_aspect
                )
                self._crop_rect = QRectF(x, y, w, h)
            elif self._crop_drag_mode and self._crop_orig_rect is not None:
                self._crop_rect = self._adjust_rect_by_handle(
                    self._crop_orig_rect, self._crop_drag_mode, delta, self._crop_aspect
                )
            rect = self.get_crop_rect()
            if rect:
                self.crop_changed.emit(*rect)
            self.viewport().update()
            return

        if self._tool == "move_selection" and self._sel_drag_mode and self._sel_orig_bbox is not None:
            self._sel_bbox = self._adjust_rect_by_handle(self._sel_orig_bbox, self._sel_drag_mode, delta)
            self.viewport().update()
            return

        if self._tool in ("select_rect", "select_ellipse"):
            self._sel_drag_rect = QRectF(self._drag_start_scene, clamped).normalized()
            self.viewport().update()
            return

        if self._tool == "select_freehand":
            self._freehand_pts.append((clamped.x(), clamped.y()))
            self.viewport().update()
            return

        if self._tool in self.DRAW_STROKE_TOOLS:
            self._stroke_pts.append((clamped.x(), clamped.y()))
            self.viewport().update()
            return

        if self._tool in self.SHAPE_TOOLS:
            self._shape_end = (clamped.x(), clamped.y())
            self.viewport().update()
            return

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton or self._space_panning:
            super().mouseReleaseEvent(event)
            if self._tool != "move":
                self.setDragMode(QGraphicsView.NoDrag)
            return

        if not self._is_dragging:
            super().mouseReleaseEvent(event)
            return

        self._is_dragging = False
        if self._tool == "crop":
            self._crop_drag_mode = None
            rect = self.get_crop_rect()
            if rect:
                self.crop_changed.emit(*rect)
            self.viewport().update()
            return

        if self._tool == "move_selection" and self._sel_drag_mode and self._selection_mask is not None:
            if self._sel_bbox is not None:
                r = self._sel_bbox
                if self._sel_drag_mode == "move" and self._sel_orig_bbox is not None:
                    dx = r.x() - self._sel_orig_bbox.x()
                    dy = r.y() - self._sel_orig_bbox.y()
                    new_mask = selection.move_mask(self._selection_mask, dx, dy)
                else:
                    new_mask = selection.resize_mask(self._selection_mask, r.x(), r.y(), r.width(), r.height())
                self.set_selection_mask(new_mask)
                self.selection_updated.emit(new_mask)
            self._sel_drag_mode = None
            return

        if self._tool == "select_rect" and self._sel_drag_rect is not None:
            r = self._sel_drag_rect
            mask = selection.rect_selection_mask((self._image_h, self._image_w), r.x(), r.y(), r.width(), r.height())
            self._sel_drag_rect = None
            self.set_selection_mask(mask if np.any(mask > 0) else None)
            self.selection_updated.emit(self._selection_mask)
            return

        if self._tool == "select_ellipse" and self._sel_drag_rect is not None:
            r = self._sel_drag_rect
            mask = selection.ellipse_selection_mask((self._image_h, self._image_w), r.x(), r.y(), r.width(), r.height())
            self._sel_drag_rect = None
            self.set_selection_mask(mask if np.any(mask > 0) else None)
            self.selection_updated.emit(self._selection_mask)
            return

        if self._tool == "select_freehand":
            mask = selection.freehand_selection_mask((self._image_h, self._image_w), self._freehand_pts)
            self._freehand_pts = []
            self.set_selection_mask(mask if np.any(mask > 0) else None)
            self.selection_updated.emit(self._selection_mask)
            return

        if self._tool in self.DRAW_STROKE_TOOLS and self._stroke_pts:
            pts = list(self._stroke_pts)
            self._stroke_pts = []
            meta = {"clone_source": self._clone_source}
            self.stroke_completed.emit(self._tool, pts, meta)
            self.viewport().update()
            return

        if self._tool in self.SHAPE_TOOLS and self._shape_start and self._shape_end:
            p1, p2 = self._shape_start, self._shape_end
            self._shape_start = None
            self._shape_end = None
            self.shape_completed.emit(self._tool, p1, p2, {})
            self.viewport().update()
            return

    def mouseDoubleClickEvent(self, event):
        if self._tool == "crop" and self._crop_rect is not None:
            self.apply_crop()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if self._tool == "crop":
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.apply_crop()
                return
            if event.key() == Qt.Key_Escape:
                self.cancel_crop()
                return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Context Menu
    # ------------------------------------------------------------------
    def _show_context_menu(self, pos):
        menu = QMenu(self)
        menu.addAction("Fit to Screen", lambda: self.fit_to_view())
        menu.addAction("Actual Size (100%)", lambda: self.actual_size())
        menu.addAction("Center Image", lambda: self.center_image())
        menu.addSeparator()
        menu.addAction("Copy Image", lambda: self.context_action.emit("copy"))
        menu.addAction("Paste Image", lambda: self.context_action.emit("paste"))
        menu.addSeparator()
        grid_act = menu.addAction("Show Grid", lambda: self.context_action.emit("toggle_grid"))
        grid_act.setCheckable(True)
        grid_act.setChecked(self._show_grid)
        ruler_act = menu.addAction("Show Rulers", lambda: self.context_action.emit("toggle_rulers"))
        ruler_act.setCheckable(True)
        ruler_act.setChecked(self._show_rulers)
        if self._image_w > 0:
            scene_pt = self.mapToScene(pos)
            menu.addAction("Add Horizontal Guide Here", lambda: self.add_guide("h", scene_pt.y()))
            menu.addAction("Add Vertical Guide Here", lambda: self.add_guide("v", scene_pt.x()))
        if self._guides_h or self._guides_v:
            menu.addAction("Clear Guides", self.clear_guides)
        if self._selection_mask is not None:
            menu.addSeparator()
            menu.addAction("Clear Selection", self.clear_selection)
        if self._crop_rect is not None:
            menu.addSeparator()
            menu.addAction("Apply Crop", self.apply_crop)
            menu.addAction("Cancel Crop", self.cancel_crop)
        menu.exec(self.mapToGlobal(pos))

    # ------------------------------------------------------------------
    # Custom Painting: Checkerboard, Grid, Guides, Crop, Selection, Brush
    # ------------------------------------------------------------------
    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        if self._has_alpha and self._image_w > 0:
            painter.fillRect(QRectF(0, 0, self._image_w, self._image_h), self._checker_brush)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._image_w == 0 or self._image_h == 0:
            return

        inv = 1.0 / max(0.05, self._zoom)

        # Grid overlay
        if self._show_grid:
            pen = QPen(QColor(148, 163, 184, 70), inv)
            painter.setPen(pen)
            step = self._grid_size
            for x in range(0, self._image_w + 1, step):
                painter.drawLine(QPointF(x, 0), QPointF(x, self._image_h))
            for y in range(0, self._image_h + 1, step):
                painter.drawLine(QPointF(0, y), QPointF(self._image_w, y))

        # Guides overlay
        if self._show_guides:
            pen = QPen(QColor(56, 189, 248, 210), inv, Qt.DashLine)
            painter.setPen(pen)
            for gy in self._guides_h:
                painter.drawLine(QPointF(0, gy), QPointF(self._image_w, gy))
            for gx in self._guides_v:
                painter.drawLine(QPointF(gx, 0), QPointF(gx, self._image_h))

        # Crop overlay
        if self._crop_rect is not None and not self._crop_rect.isEmpty():
            r = self._crop_rect
            shade = QColor(0, 0, 0, 140)
            full = QRectF(0, 0, self._image_w, self._image_h)
            painter.fillRect(QRectF(full.left(), full.top(), full.width(), max(0.0, r.top() - full.top())), shade)
            painter.fillRect(QRectF(full.left(), r.bottom(), full.width(), max(0.0, full.bottom() - r.bottom())), shade)
            painter.fillRect(QRectF(full.left(), r.top(), max(0.0, r.left() - full.left()), r.height()), shade)
            painter.fillRect(QRectF(r.right(), r.top(), max(0.0, full.right() - r.right()), r.height()), shade)

            # Border & rule of thirds
            painter.setPen(QPen(QColor("#3B82F6"), 2 * inv))
            painter.drawRect(r)
            painter.setPen(QPen(QColor(255, 255, 255, 110), inv, Qt.DashLine))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                painter.drawLine(QPointF(r.left() + r.width() * frac, r.top()), QPointF(r.left() + r.width() * frac, r.bottom()))
                painter.drawLine(QPointF(r.left(), r.top() + r.height() * frac), QPointF(r.right(), r.top() + r.height() * frac))

            # Resize handles
            hs = HANDLE_PX * inv
            painter.setBrush(QColor("#FFFFFF"))
            painter.setPen(QPen(QColor("#3B82F6"), inv))
            for pt in self._rect_handles(r).values():
                painter.drawRect(QRectF(pt.x() - hs / 2, pt.y() - hs / 2, hs, hs))

        # Active selection overlay
        if self._sel_drag_rect is not None:
            pen = QPen(QColor("#38BDF8"), 1.5 * inv, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(56, 189, 248, 35))
            if self._tool == "select_ellipse":
                painter.drawEllipse(self._sel_drag_rect)
            else:
                painter.drawRect(self._sel_drag_rect)

        if self._sel_bbox is not None:
            pen = QPen(QColor("#FACC15"), 1.5 * inv, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(self._sel_bbox)
            if self._tool == "move_selection":
                hs = HANDLE_PX * inv
                painter.setBrush(QColor("#FACC15"))
                for pt in self._rect_handles(self._sel_bbox).values():
                    painter.drawRect(QRectF(pt.x() - hs / 2, pt.y() - hs / 2, hs, hs))

        if self._freehand_pts and len(self._freehand_pts) >= 2:
            pen = QPen(QColor("#FACC15"), 1.5 * inv, Qt.DashLine)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self._freehand_pts]))

        # Live drawing stroke preview
        if self._stroke_pts and len(self._stroke_pts) >= 2:
            preview_col = self._brush_color if self._tool in ("brush", "pencil") else QColor(248, 113, 113, 190)
            pen = QPen(preview_col, max(1.0, self._brush_size), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in self._stroke_pts]))

        # Live shape/gradient preview
        if self._shape_start and self._shape_end:
            p1 = QPointF(*self._shape_start)
            p2 = QPointF(*self._shape_end)
            pen = QPen(self._brush_color, 2 * inv, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            if self._tool == "rect":
                painter.drawRect(QRectF(p1, p2).normalized())
            elif self._tool == "ellipse":
                painter.drawEllipse(QRectF(p1, p2).normalized())
            else:
                painter.drawLine(p1, p2)

        # Clone source crosshair marker
        if self._tool == "clone" and self._clone_source is not None:
            sx, sy = self._clone_source
            cs = 10 * inv
            painter.setPen(QPen(QColor("#22C55E"), 1.5 * inv))
            painter.drawLine(QPointF(sx - cs, sy), QPointF(sx + cs, sy))
            painter.drawLine(QPointF(sx, sy - cs), QPointF(sx, sy + cs))
            painter.drawEllipse(QPointF(sx, sy), cs * 0.6, cs * 0.6)

        # Brush cursor circle preview
        if self._tool in self.DRAW_STROKE_TOOLS and self._hover_scene is not None:
            r = max(1.0, self._brush_size / 2.0)
            painter.setPen(QPen(QColor(255, 255, 255, 210), inv))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(self._hover_scene, r, r)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._show_rulers:
            self._top_ruler.update()
            self._left_ruler.update()
