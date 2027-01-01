import os
import sys

# Ensure project root is on sys.path when launched directly (python app/main.py)
if not getattr(sys, "frozen", False):
    _ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

import cv2
import matplotlib.pyplot as plt
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPixmap
from PySide6.QtPrintSupport import QPrintDialog, QPrinter
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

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
    image_properties,
    noise_models,
    quality_metrics,
    restoration,
    selection,
    spatial_filters,
    tone_adjustments,
    transformations,
)
from app.services.export_service import export_image, export_processing_report
from app.services.history_manager import HistoryManager
from app.services.layer_manager import BLEND_MODES, LayerStack
from app.services.preferences_service import (
    add_recent_file,
    load_preferences,
    save_preferences,
)
from app.services.project_service import (
    clear_recovery,
    load_project,
    load_recovery,
    record_recent_project,
    save_project,
    save_recovery,
)
from app.ui.dialogs import (
    CustomCropDialog,
    NewImageDialog,
    PreferencesDialog,
    StraightenDialog,
)
from app.ui.editor_canvas import ImageCanvas
from app.ui.frequency_domain_window import FrequencyDomainWindow
from app.ui.histogram_window import HistogramWindow
from app.ui.learning_center import LearningCenterWidget
from app.ui.styles import get_stylesheet


def _numpy_to_qimage(image: np.ndarray) -> QImage:
    if image.ndim == 2:
        arr = np.ascontiguousarray(image)
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    if image.shape[2] == 4:
        rgba = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
        h, w, ch = rgba.shape
        return QImage(rgba.data, w, h, ch * w, QImage.Format_RGBA8888).copy()
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def _qimage_to_numpy(qimg: QImage) -> np.ndarray:
    conv = qimg.convertToFormat(QImage.Format_RGBA8888)
    w, h = conv.width(), conv.height()
    ptr = conv.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, conv.bytesPerLine()))
    rgba = arr[:, : w * 4].reshape((h, w, 4)).copy()
    if np.all(rgba[:, :, 3] == 255):
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


class MiniPhotoShop(QMainWindow):
    """Affinity-inspired professional desktop photo editor & CV learning system."""

    _duplicate_windows = []

    def __init__(self, initial_image=None, check_recovery=True):
        super().__init__()
        self.setWindowTitle("Mini Photo Shop - Professional & Academic Studio")
        self.resize(1520, 920)

        self.prefs = load_preferences()
        self.history = HistoryManager()
        self.layers = LayerStack()
        self.current_path = None
        self.current_project_path = None
        self.dirty = False
        self.last_export_info = None
        self.showing_before = False
        self.active_tool = "move"
        self.selection_mask = None
        self._tool_buttons = {}

        self._build_canvas()
        self._build_menus()
        self._build_toolbars()
        self._build_docks()
        self._build_status_bar()
        self._apply_theme(self.prefs.get("theme", "dark"))
        self._apply_view_prefs()
        self._refresh_recent_menus()
        self._refresh_dashboard()

        # Autosave timer
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self._autosave_tick)
        self._configure_autosave()

        if initial_image is not None:
            self.layers.set_background(initial_image.copy())
            self.history.set_original(initial_image.copy(), layers_snapshot=self.layers.snapshot())
            self._update_previews()
            self.canvas.fit_to_view()
            self._refresh_dashboard()
            self._refresh_layers_list()
        elif check_recovery:
            QTimer.singleShot(250, self._check_crash_recovery)

    # ------------------------------------------------------------------
    # Workspace Construction
    # ------------------------------------------------------------------
    def _build_canvas(self):
        self.canvas = ImageCanvas(self)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.canvas.open_requested.connect(self.open_image)
        self.canvas.file_dropped.connect(self._load_image_from_path)
        self.canvas.crop_selected.connect(self._apply_crop_rect)
        self.canvas.crop_changed.connect(self._on_crop_changed)
        self.canvas.selection_updated.connect(self._on_selection_updated)
        self.canvas.stroke_completed.connect(self._on_stroke_completed)
        self.canvas.shape_completed.connect(self._on_shape_completed)
        self.canvas.point_clicked.connect(self._on_canvas_point_clicked)
        self.canvas.cursor_moved.connect(self._on_cursor_moved)
        self.canvas.clone_source_set.connect(
            lambda x, y: self.status_label.setText(f"Clone source set at ({x}, {y}). Drag to stamp.")
        )
        self.canvas.context_action.connect(self._on_canvas_context_action)
        self.setCentralWidget(self.canvas)

    def _action(self, text, slot, shortcut=None, tooltip=None, checkable=False):
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        if tooltip:
            act.setToolTip(tooltip)
            act.setStatusTip(tooltip)
        act.setCheckable(checkable)
        act.triggered.connect(slot)
        return act

    def _build_menus(self):
        mb = self.menuBar()

        # File
        file_menu = mb.addMenu("&File")
        file_menu.addAction(self._action("New Image...", self.new_image, "Ctrl+N", "Create a new blank canvas"))
        file_menu.addAction(self._action("Open Image...", self.open_image, "Ctrl+O", "Open PNG, JPG, JPEG, or BMP"))
        self.recent_menu = file_menu.addMenu("Recent Files")
        file_menu.addSeparator()
        file_menu.addAction(self._action("Open Project (.mps)...", self.open_mps_project, tooltip="Reopen a saved .mps project"))
        file_menu.addAction(self._action("Save Project (.mps)...", self.save_mps_project, tooltip="Save layers & metadata as .mps"))
        file_menu.addSeparator()
        file_menu.addAction(self._action("Save", self.quick_save, "Ctrl+S", "Save current image"))
        file_menu.addAction(self._action("Save As...", self.save_image, "Ctrl+Shift+S", "Save image to a new path"))
        file_menu.addAction(self._action("Export...", self.save_image, tooltip="Export image as PNG, JPEG, or BMP"))
        file_menu.addAction(self._action("Export Report (.md)...", self.export_report))
        file_menu.addSeparator()
        file_menu.addAction(self._action("Print...", self.print_image, "Ctrl+P", "Print current image"))
        file_menu.addAction(self._action("Close Image", self.close_image, "Ctrl+W", "Close current image"))
        file_menu.addSeparator()
        file_menu.addAction(self._action("Preferences...", self.open_preferences, tooltip="Theme, grid, autosave settings"))
        file_menu.addAction(self._action("Exit", self.close, "Ctrl+Q"))

        # Edit
        edit_menu = mb.addMenu("&Edit")
        edit_menu.addAction(self._action("Undo", self.undo_action, "Ctrl+Z", "Undo last operation"))
        edit_menu.addAction(self._action("Redo", self.redo_action, "Ctrl+Y", "Redo undone operation"))
        edit_menu.addSeparator()
        edit_menu.addAction(self._action("Copy Image", self.copy_image, "Ctrl+C", "Copy current image to clipboard"))
        edit_menu.addAction(self._action("Paste Image", self.paste_image, "Ctrl+V", "Paste image from clipboard"))
        edit_menu.addSeparator()
        edit_menu.addAction(self._action("Reset to Original", self.reset_image, tooltip="Revert image to original"))

        # Image
        image_menu = mb.addMenu("&Image")
        image_menu.addAction(self._action("Interactive Crop", lambda: self._set_tool("crop"), "C", "Drag handles to crop"))
        image_menu.addAction(self._action("Custom Crop...", self.open_custom_crop, tooltip="Crop by exact dimensions & aspect ratio"))
        image_menu.addAction(self._action("Straighten...", self.open_straighten, tooltip="Rotate by fine angle"))
        image_menu.addAction(self._action("Duplicate Image", self.duplicate_image, tooltip="Open a duplicate copy in a new window"))
        image_menu.addSeparator()
        image_menu.addAction(self._action("Rotate 90° Clockwise", lambda: self._run_quick(lambda i: geometric.rotate_image(i, -90), "Rotate 90° CW")))
        image_menu.addAction(self._action("Rotate 90° Counterclockwise", lambda: self._run_quick(lambda i: geometric.rotate_image(i, 90), "Rotate 90° CCW")))
        image_menu.addAction(self._action("Rotate 180°", lambda: self._run_quick(lambda i: geometric.rotate_image(i, 180), "Rotate 180°")))
        image_menu.addAction(self._action("Flip Horizontal", lambda: self._run_quick(lambda i: geometric.flip_image(i, "horizontal"), "Flip Horizontal")))
        image_menu.addAction(self._action("Flip Vertical", lambda: self._run_quick(lambda i: geometric.flip_image(i, "vertical"), "Flip Vertical")))
        image_menu.addSeparator()
        image_menu.addAction(self._action("Convert to Grayscale", self.convert_grayscale))
        image_menu.addAction(self._action("Auto Enhance", lambda: self._run_quick(creative_effects.auto_enhance, "Auto Enhance")))
        image_menu.addAction(self._action("Auto White Balance", lambda: self._run_quick(color_adjustments.auto_white_balance, "Auto White Balance")))

        # Select
        select_menu = mb.addMenu("&Select")
        select_menu.addAction(self._action("Rectangle Selection", lambda: self._set_tool("select_rect"), "M"))
        select_menu.addAction(self._action("Ellipse Selection", lambda: self._set_tool("select_ellipse")))
        select_menu.addAction(self._action("Freehand Lasso Selection", lambda: self._set_tool("select_freehand"), "L"))
        select_menu.addAction(self._action("Color-Based Selection", lambda: self._set_tool("select_color"), "W"))
        select_menu.addAction(self._action("Move / Resize Selection", lambda: self._set_tool("move_selection")))
        select_menu.addSeparator()
        select_menu.addAction(self._action("Invert Selection", self.invert_selection))
        select_menu.addAction(self._action("Clear Selection", self.clear_selection, "Ctrl+D"))

        # View
        view_menu = mb.addMenu("&View")
        view_menu.addAction(self._action("Zoom In", self.canvas.zoom_in, "Ctrl+="))
        view_menu.addAction(self._action("Zoom Out", self.canvas.zoom_out, "Ctrl+-"))
        view_menu.addAction(self._action("Fit to Screen", self.canvas.fit_to_view, "Ctrl+0"))
        view_menu.addAction(self._action("Actual Size (100%)", self.canvas.actual_size, "Ctrl+1"))
        view_menu.addAction(self._action("Center Image", self.canvas.center_image))
        view_menu.addSeparator()
        view_menu.addAction(self._action("Toggle Full Screen", self.toggle_fullscreen, "F11"))
        view_menu.addAction(self._action("Toggle Before / After", self.toggle_before_after, "Space"))
        view_menu.addSeparator()
        self.grid_action = self._action("Show Grid", self.toggle_grid, "Ctrl+'", checkable=True)
        self.ruler_action = self._action("Show Rulers", self.toggle_rulers, "Ctrl+R", checkable=True)
        view_menu.addAction(self.grid_action)
        view_menu.addAction(self.ruler_action)
        view_menu.addAction(self._action("Add Horizontal Guide", self._add_h_guide))
        view_menu.addAction(self._action("Add Vertical Guide", self._add_v_guide))
        view_menu.addAction(self._action("Clear Guides", self.canvas.clear_guides))
        view_menu.addSeparator()
        view_menu.addAction(self._action("Toggle Dark / Light Theme", self.toggle_theme, "Ctrl+Shift+T"))

        # Academic
        academic_menu = mb.addMenu("&Academic")
        academic_menu.addAction(self._action("Histogram Analysis...", self.open_histogram_analysis))
        academic_menu.addAction(
            self._action(
                "Chapter 4 Frequency Lab...",
                lambda: FrequencyDomainWindow(self.history.current_image, self).exec(),
            )
        )

        # Quick single-letter tool shortcuts
        for key, tool_name in [
            ("V", "move"), ("B", "brush"), ("N", "pencil"),
            ("E", "eraser"), ("G", "fill"), ("T", "text"),
            ("J", "heal"), ("S", "clone"),
        ]:
            act = QAction(self)
            act.setShortcut(QKeySequence(key))
            act.triggered.connect(lambda _, tn=tool_name: self._set_tool(tn))
            self.addAction(act)

    def _build_toolbars(self):
        # Main Toolbar
        top_tb = QToolBar("Main Toolbar", self)
        top_tb.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, top_tb)
        top_tb.addAction(self._action("New", self.new_image, tooltip="New blank image (Ctrl+N)"))
        top_tb.addAction(self._action("Open", self.open_image, tooltip="Open image (Ctrl+O)"))
        top_tb.addAction(self._action("Save", self.quick_save, tooltip="Save image (Ctrl+S)"))
        top_tb.addSeparator()
        top_tb.addAction(self._action("Undo", self.undo_action, tooltip="Undo (Ctrl+Z)"))
        top_tb.addAction(self._action("Redo", self.redo_action, tooltip="Redo (Ctrl+Y)"))
        top_tb.addAction(self._action("Copy", self.copy_image, tooltip="Copy to clipboard (Ctrl+C)"))
        top_tb.addAction(self._action("Paste", self.paste_image, tooltip="Paste from clipboard (Ctrl+V)"))
        top_tb.addSeparator()
        top_tb.addAction(self._action("Before/After", self.toggle_before_after, tooltip="Toggle Original vs Edited (Space)"))
        top_tb.addAction(self._action("Fit", self.canvas.fit_to_view, tooltip="Fit image to window (Ctrl+0)"))
        top_tb.addAction(self._action("100%", self.canvas.actual_size, tooltip="Actual size (Ctrl+1)"))
        top_tb.addAction(self._action("Zoom +", self.canvas.zoom_in, tooltip="Zoom in (Ctrl+=)"))
        top_tb.addAction(self._action("Zoom -", self.canvas.zoom_out, tooltip="Zoom out (Ctrl+-)"))
        top_tb.addSeparator()
        reset_btn = QPushButton("Reset")
        reset_btn.setProperty("variant", "ghost")
        reset_btn.setToolTip("Revert image to original")
        reset_btn.clicked.connect(self.reset_image)
        top_tb.addWidget(reset_btn)

        export_btn = QPushButton("Export")
        export_btn.setProperty("variant", "primary")
        export_btn.setToolTip("Export image as PNG, JPG, or BMP")
        export_btn.clicked.connect(self.save_image)
        top_tb.addWidget(export_btn)

        # Context-Sensitive Tool Options Bar
        self.addToolBarBreak(Qt.TopToolBarArea)
        opt_tb = QToolBar("Tool Options", self)
        opt_tb.setObjectName("optionsBar")
        opt_tb.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, opt_tb)

        self.primary_color_btn = QPushButton()
        self.primary_color_btn.setFixedSize(26, 22)
        self.primary_color_btn.setToolTip("Primary color (Brush, Pencil, Shapes, Text, Fill)")
        self.primary_color_btn.clicked.connect(lambda: self._pick_color("primary"))

        self.secondary_color_btn = QPushButton()
        self.secondary_color_btn.setFixedSize(26, 22)
        self.secondary_color_btn.setToolTip("Secondary color (Eraser BG, Gradient end)")
        self.secondary_color_btn.clicked.connect(lambda: self._pick_color("secondary"))

        opt_tb.addWidget(QLabel("FG:"))
        opt_tb.addWidget(self.primary_color_btn)
        opt_tb.addWidget(QLabel("BG:"))
        opt_tb.addWidget(self.secondary_color_btn)
        opt_tb.addSeparator()

        opt_tb.addWidget(QLabel("Size:"))
        self.brush_size_spin = QSpinBox()
        self.brush_size_spin.setRange(1, 150)
        self.brush_size_spin.setValue(int(self.prefs.get("brush_size", 16)))
        self.brush_size_spin.setToolTip("Brush / Pencil / Eraser / Retouch size (px)")
        self.brush_size_spin.valueChanged.connect(self._sync_brush_options)
        opt_tb.addWidget(self.brush_size_spin)

        opt_tb.addWidget(QLabel("Hardness:"))
        self.brush_hardness_spin = QSpinBox()
        self.brush_hardness_spin.setRange(0, 100)
        self.brush_hardness_spin.setSuffix("%")
        self.brush_hardness_spin.setValue(int(round(self.prefs.get("brush_hardness", 0.8) * 100)))
        self.brush_hardness_spin.setToolTip("Brush edge hardness (0% soft, 100% crisp)")
        self.brush_hardness_spin.valueChanged.connect(self._sync_brush_options)
        opt_tb.addWidget(self.brush_hardness_spin)

        opt_tb.addWidget(QLabel("Tol:"))
        self.tolerance_spin = QSpinBox()
        self.tolerance_spin.setRange(0, 255)
        self.tolerance_spin.setValue(25)
        self.tolerance_spin.setToolTip("Tolerance for Fill and Color-Based Selection")
        opt_tb.addWidget(self.tolerance_spin)

        self.shape_fill_chk = QCheckBox("Fill")
        self.shape_fill_chk.setToolTip("Fill Rectangle and Ellipse shapes")
        opt_tb.addWidget(self.shape_fill_chk)

        opt_tb.addSeparator()
        opt_tb.addWidget(QLabel("Crop Ratio:"))
        self.crop_ratio_combo = QComboBox()
        self.crop_ratio_combo.addItems(list(drawing.ASPECT_RATIOS.keys()))
        self.crop_ratio_combo.setToolTip("Lock interactive crop aspect ratio")
        self.crop_ratio_combo.currentTextChanged.connect(
            lambda r: self.canvas.set_crop_aspect_ratio(drawing.ASPECT_RATIOS.get(r))
        )
        opt_tb.addWidget(self.crop_ratio_combo)

        apply_crop_btn = QPushButton("Apply Crop")
        apply_crop_btn.setToolTip("Confirm active crop rectangle (Enter / Double-click)")
        apply_crop_btn.clicked.connect(self.canvas.apply_crop)
        cancel_crop_btn = QPushButton("Cancel")
        cancel_crop_btn.setProperty("variant", "ghost")
        cancel_crop_btn.setToolTip("Cancel active crop rectangle (Esc)")
        cancel_crop_btn.clicked.connect(self.canvas.cancel_crop)
        opt_tb.addWidget(apply_crop_btn)
        opt_tb.addWidget(cancel_crop_btn)

        opt_tb.addSeparator()
        self.sel_only_chk = QCheckBox("Sel Only")
        self.sel_only_chk.setChecked(True)
        self.sel_only_chk.setToolTip("Restrict filters & adjustments to the active selection")
        opt_tb.addWidget(self.sel_only_chk)
        clear_sel_btn = QPushButton("Clear Sel")
        clear_sel_btn.setProperty("variant", "ghost")
        clear_sel_btn.setToolTip("Clear active selection (Ctrl+D)")
        clear_sel_btn.clicked.connect(self.clear_selection)
        opt_tb.addWidget(clear_sel_btn)

        self._update_color_swatches()
        self._sync_brush_options()

    def _build_docks(self):
        # Left Dock 1: Interactive Tool Palette (Navigation, Crop, Selection, Drawing, Retouch)
        tools_dock = QDockWidget("Tools", self)
        tools_widget = QWidget()
        grid = QGridLayout(tools_widget)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setSpacing(4)

        tool_specs = [
            ("move", "Move", "Pan & view image (V)"),
            ("crop", "Crop", "Interactive crop with handles (C)"),
            ("select_rect", "Rect Sel", "Rectangle selection (M)"),
            ("select_ellipse", "Oval Sel", "Ellipse selection"),
            ("select_freehand", "Lasso", "Freehand polygon selection (L)"),
            ("select_color", "Color Sel", "Color-based selection (W)"),
            ("move_selection", "Move Sel", "Move or resize active selection"),
            ("brush", "Brush", "Soft/hard paint brush (B)"),
            ("pencil", "Pencil", "Crisp hard-edged pencil (N)"),
            ("eraser", "Eraser", "Erase to BG/alpha (E)"),
            ("fill", "Fill", "Flood fill region (G)"),
            ("gradient", "Gradient", "Drag linear gradient"),
            ("text", "Text", "Click to place text (T)"),
            ("rect", "Rect", "Drag to draw rectangle"),
            ("ellipse", "Ellipse", "Drag to draw ellipse"),
            ("line", "Line", "Drag to draw line"),
            ("arrow", "Arrow", "Drag to draw arrow"),
            ("heal", "Heal", "OpenCV inpainting heal brush (J)"),
            ("clone", "Clone", "Alt+Click source, drag to clone (S)"),
            ("blur_brush", "Blur", "Localized blur brush"),
            ("sharpen_brush", "Sharpen", "Localized sharpen brush"),
        ]
        self.tool_btn_group = QButtonGroup(self)
        self.tool_btn_group.setExclusive(True)
        for idx, (tid, label, tip) in enumerate(tool_specs):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _, t=tid: self._set_tool(t))
            if tid == "move":
                btn.setChecked(True)
            self.tool_btn_group.addButton(btn)
            self._tool_buttons[tid] = btn
            grid.addWidget(btn, idx // 2, idx % 2)
        tools_dock.setWidget(tools_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, tools_dock)

        # Left Dock 2: Module Buttons
        left_dock = QDockWidget("Modules", self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        lw_mod = QWidget()
        lm_layout = QVBoxLayout(lw_mod)
        lm_layout.setContentsMargins(6, 4, 6, 4)
        lm_layout.setSpacing(2)
        self.module_btn_group = QButtonGroup(self)
        self.module_btn_group.setExclusive(True)
        module_names = [
            "1. Dashboard",
            "2. Upload",
            "3. Photo Editor",
            "4. Enhancement",
            "5. Filters",
            "6. Histogram",
            "7. CV Tools",
            "8. History",
            "9. Export",
            "10. Frequency (Ch 4)",
            "11. Restoration (Ch 5)",
            "12. Learning Center",
            "13. Pro Light & Presets",
        ]
        for idx, name in enumerate(module_names):
            btn = QPushButton(name)
            btn.setProperty("class", "moduleBtn")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _, i=idx: self._on_nav_changed(i))
            self.module_btn_group.addButton(btn, idx)
            lm_layout.addWidget(btn)
        lm_layout.addStretch()
        scroll.setWidget(lw_mod)
        left_dock.setWidget(scroll)
        self.addDockWidget(Qt.LeftDockWidgetArea, left_dock)

        # Right Dock 1: Active Module Controls
        modules_dock = QDockWidget("Tool Controls", self)
        modules_container = QWidget()
        ml = QVBoxLayout(modules_container)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_dashboard_page())
        self.pages.addWidget(self._build_upload_page())
        self.pages.addWidget(self._build_editor_page())
        self.pages.addWidget(self._build_enhancement_page())
        self.pages.addWidget(self._build_filters_page())
        self.pages.addWidget(self._build_histogram_page())
        self.pages.addWidget(self._build_cv_page())
        self.pages.addWidget(self._build_history_page())
        self.pages.addWidget(self._build_export_page())
        self.pages.addWidget(self._build_frequency_page())
        self.pages.addWidget(self._build_restoration_page())
        self.pages.addWidget(LearningCenterWidget())
        self.pages.addWidget(self._build_pro_editing_page())
        ml.addWidget(self.pages)

        modules_dock.setWidget(modules_container)
        self.addDockWidget(Qt.RightDockWidgetArea, modules_dock)

        # Right Dock 2: Layers
        layers_dock = QDockWidget("Layers", self)
        lw = QWidget()
        ll = QVBoxLayout(lw)
        self.layers_list = QListWidget()
        self.layers_list.currentRowChanged.connect(self._on_layer_selected)
        ll.addWidget(self.layers_list)

        btn_row = QHBoxLayout()
        vis_btn = QPushButton("Vis")
        vis_btn.setToolTip("Toggle layer visibility")
        vis_btn.clicked.connect(self._toggle_layer_visibility)
        dup_btn = QPushButton("Dup")
        dup_btn.setToolTip("Duplicate selected layer")
        dup_btn.clicked.connect(self._duplicate_active_layer)
        up_btn = QPushButton("Up")
        up_btn.setToolTip("Move layer up")
        up_btn.clicked.connect(self._move_layer_up)
        down_btn = QPushButton("Down")
        down_btn.setToolTip("Move layer down")
        down_btn.clicked.connect(self._move_layer_down)
        btn_row.addWidget(vis_btn)
        btn_row.addWidget(dup_btn)
        btn_row.addWidget(up_btn)
        btn_row.addWidget(down_btn)
        ll.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        ren_btn = QPushButton("Rename")
        ren_btn.setToolTip("Rename selected layer")
        ren_btn.clicked.connect(self._rename_active_layer)
        lock_btn = QPushButton("Lock")
        lock_btn.setToolTip("Lock or unlock selected layer to prevent edits")
        lock_btn.clicked.connect(self._toggle_layer_lock)
        del_btn = QPushButton("Del")
        del_btn.setProperty("variant", "danger")
        del_btn.setToolTip("Delete selected layer (cannot delete last or locked layer)")
        del_btn.clicked.connect(self._delete_active_layer)
        btn_row2.addWidget(ren_btn)
        btn_row2.addWidget(lock_btn)
        btn_row2.addWidget(del_btn)
        ll.addLayout(btn_row2)

        self.blend_combo = QComboBox()
        self.blend_combo.addItems(BLEND_MODES)
        self.blend_combo.currentTextChanged.connect(self._on_blend_mode_changed)
        ll.addWidget(QLabel("Blend Mode:"))
        ll.addWidget(self.blend_combo)

        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_layer_opacity_changed)
        ll.addWidget(QLabel("Layer Opacity:"))
        ll.addWidget(self.opacity_slider)

        layers_dock.setWidget(lw)
        self.addDockWidget(Qt.RightDockWidgetArea, layers_dock)

    def _build_status_bar(self):
        self.status_label = QLabel("Ready. Open or drag & drop an image to begin.")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(140)
        self.progress_bar.hide()
        self.cursor_label = QLabel("XY: -")
        self.sel_label = QLabel("Sel: None")
        self.tool_label = QLabel("Tool: Move")
        self.dims_label = QLabel("Dimensions: -")
        self.zoom_label = QLabel("Zoom: 100%")

        sb = self.statusBar()
        sb.addWidget(self.status_label, stretch=1)
        sb.addPermanentWidget(self.progress_bar)
        sb.addPermanentWidget(self.cursor_label)
        sb.addPermanentWidget(self.sel_label)
        sb.addPermanentWidget(self.tool_label)
        sb.addPermanentWidget(self.dims_label)
        sb.addPermanentWidget(self.zoom_label)

    # ------------------------------------------------------------------
    # Tool Options & Theme Helpers
    # ------------------------------------------------------------------
    def _apply_theme(self, theme: str):
        self.prefs["theme"] = theme
        self.setStyleSheet(get_stylesheet(theme))
        self.canvas.set_theme(theme)

    def _apply_view_prefs(self):
        show_grid = bool(self.prefs.get("show_grid", False))
        show_rulers = bool(self.prefs.get("show_rulers", False))
        self.grid_action.setChecked(show_grid)
        self.ruler_action.setChecked(show_rulers)
        self.canvas.set_grid_size(int(self.prefs.get("grid_size", 32)))
        self.canvas.set_grid_visible(show_grid)
        self.canvas.set_rulers_visible(show_rulers)

    def _update_color_swatches(self):
        pb, pg, pr = self.prefs.get("primary_color", [255, 140, 40])
        sb, sg, sr = self.prefs.get("secondary_color", [255, 255, 255])
        self.primary_color_btn.setStyleSheet(
            f"background-color: rgb({pr},{pg},{pb}); border: 1px solid #64748B; border-radius: 4px;"
        )
        self.secondary_color_btn.setStyleSheet(
            f"background-color: rgb({sr},{sg},{sb}); border: 1px solid #64748B; border-radius: 4px;"
        )

    def _pick_color(self, slot: str):
        key = "primary_color" if slot == "primary" else "secondary_color"
        b, g, r = self.prefs.get(key, [255, 255, 255])
        chosen = QColorDialog.getColor(QColor(r, g, b), self, f"Select {slot.title()} Color")
        if chosen.isValid():
            self.prefs[key] = [chosen.blue(), chosen.green(), chosen.red()]
            save_preferences(self.prefs)
            self._update_color_swatches()
            self._sync_brush_options()

    def _sync_brush_options(self):
        size = self.brush_size_spin.value()
        hardness = self.brush_hardness_spin.value() / 100.0
        self.prefs["brush_size"] = size
        self.prefs["brush_hardness"] = hardness
        self.canvas.set_brush_options(
            size,
            tuple(self.prefs.get("primary_color", [255, 140, 40])),
            tuple(self.prefs.get("secondary_color", [255, 255, 255])),
        )

    def _set_tool(self, tool_name):
        self.active_tool = tool_name
        if tool_name in self._tool_buttons:
            self._tool_buttons[tool_name].setChecked(True)
        self.canvas.set_tool(tool_name)
        self.tool_label.setText(f"Tool: {tool_name.replace('_', ' ').title()}")
        if tool_name == "clone":
            self.status_label.setText("Clone tool: Alt+Click to set source point, then drag to stamp.")
        elif tool_name == "crop":
            self.status_label.setText("Crop tool: Drag handles to adjust, Enter/Double-click to apply, Esc to cancel.")

    def _on_zoom_changed(self, pct):
        self.zoom_label.setText(f"Zoom: {pct:.0f}%")

    def _on_cursor_moved(self, x, y):
        self.cursor_label.setText(f"XY: {x}, {y}")

    def _on_crop_changed(self, x, y, w, h):
        self.status_label.setText(f"Crop: x={x}, y={y}, {w}x{h} px")

    def _on_selection_updated(self, mask):
        self.selection_mask = mask
        bbox = selection.mask_bounding_box(mask) if mask is not None else None
        if bbox is None:
            self.sel_label.setText("Sel: None")
        else:
            self.sel_label.setText(f"Sel: {bbox[2]}x{bbox[3]}")

    def _on_canvas_context_action(self, action_name):
        if action_name == "copy":
            self.copy_image()
        elif action_name == "paste":
            self.paste_image()
        elif action_name == "toggle_grid":
            self.grid_action.setChecked(not self.grid_action.isChecked())
            self.toggle_grid()
        elif action_name == "toggle_rulers":
            self.ruler_action.setChecked(not self.ruler_action.isChecked())
            self.toggle_rulers()

    def _on_nav_changed(self, index):
        self.pages.setCurrentIndex(index)
        if index == 0:
            self._refresh_dashboard()
        elif index == 7:
            self._refresh_history_list()

    def _set_busy(self, busy: bool, text: str = ""):
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
            if text:
                self.status_label.setText(text)
            QApplication.processEvents()
        else:
            self.progress_bar.hide()

    # ------------------------------------------------------------------
    # Page Builders
    # ------------------------------------------------------------------
    def _build_dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("<h3>Mini Photo Shop</h3>"))
        info_group = QGroupBox("Current Session Info")
        il = QVBoxLayout(info_group)
        self.dash_info_label = QLabel("No image loaded.")
        self.dash_info_label.setWordWrap(True)
        il.addWidget(self.dash_info_label)
        layout.addWidget(info_group)

        recent_group = QGroupBox("Recently Opened")
        rl = QVBoxLayout(recent_group)
        self.recent_list = QListWidget()
        self.recent_list.itemDoubleClicked.connect(
            lambda item: self._load_image_from_path(item.data(Qt.UserRole) or item.text())
        )
        rl.addWidget(self.recent_list)
        layout.addWidget(recent_group)
        layout.addStretch()
        return page

    def _build_upload_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        new_btn = QPushButton("New Blank Image...")
        new_btn.clicked.connect(self.new_image)
        open_btn = QPushButton("Upload Image (PNG, JPG, JPEG, BMP)")
        open_btn.clicked.connect(self.open_image)
        gray_btn = QPushButton("Convert Current Image to Grayscale")
        gray_btn.clicked.connect(self.convert_grayscale)
        layout.addWidget(new_btn)
        layout.addWidget(open_btn)
        layout.addWidget(gray_btn)
        self.upload_props_label = QLabel("No image properties available.")
        self.upload_props_label.setWordWrap(True)
        layout.addWidget(self.upload_props_label)
        layout.addStretch()
        return page

    def _build_editor_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.editor_op = QComboBox()
        self.editor_op.addItems(
            [
                "Resize (Nearest)",
                "Resize (Bilinear)",
                "Resize (Bicubic)",
                "Spatial Sampling",
                "Gray-Level Quantization",
                "Rotate",
                "Flip Horizontal",
                "Flip Vertical",
                "Color Space: RGB",
                "Color Space: Grayscale",
                "Color Space: HSV",
                "Color Space: LAB",
                "Brightness",
                "Contrast",
            ]
        )
        self.editor_param = QDoubleSpinBox()
        self.editor_param.setRange(-255.0, 4000.0)
        self.editor_param.setValue(90.0)
        self.editor_width = QSpinBox()
        self.editor_width.setRange(1, 4000)
        self.editor_width.setValue(300)
        self.editor_height = QSpinBox()
        self.editor_height.setRange(1, 4000)
        self.editor_height.setValue(300)
        form.addRow("Operation:", self.editor_op)
        form.addRow("Param:", self.editor_param)
        form.addRow("Width:", self.editor_width)
        form.addRow("Height:", self.editor_height)
        layout.addLayout(form)
        apply_btn = QPushButton("Apply Photo Editor")
        apply_btn.clicked.connect(self.apply_editor_operation)
        crop_btn = QPushButton("Custom Crop Dialog...")
        crop_btn.clicked.connect(self.open_custom_crop)
        straight_btn = QPushButton("Straighten...")
        straight_btn.clicked.connect(self.open_straighten)
        layout.addWidget(apply_btn)
        layout.addWidget(crop_btn)
        layout.addWidget(straight_btn)
        layout.addStretch()
        return page

    def _build_enhancement_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.enhance_op = QComboBox()
        self.enhance_op.addItems(
            ["Image Negative", "Log Transformation", "Gamma Transformation", "Histogram Equalization"]
        )
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.1, 5.0)
        self.gamma_spin.setSingleStep(0.1)
        self.gamma_spin.setValue(1.5)
        form.addRow("Enhancement:", self.enhance_op)
        form.addRow("Gamma (γ):", self.gamma_spin)
        layout.addLayout(form)
        apply_btn = QPushButton("Apply Enhancement")
        apply_btn.clicked.connect(self.apply_enhancement)
        layout.addWidget(apply_btn)
        layout.addStretch()
        return page

    def _build_filters_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.filter_op = QComboBox()
        self.filter_op.addItems(
            ["Mean Filter", "Gaussian Filter", "Median Filter", "Salt-and-Pepper Noise", "Sharpen Image"]
        )
        self.kernel_spin = QSpinBox()
        self.kernel_spin.setRange(3, 15)
        self.kernel_spin.setSingleStep(2)
        self.kernel_spin.setValue(3)
        self.border_combo = QComboBox()
        self.border_combo.addItems(["replicate", "zero"])
        form.addRow("Filter:", self.filter_op)
        form.addRow("Kernel:", self.kernel_spin)
        form.addRow("Padding:", self.border_combo)
        layout.addLayout(form)
        apply_btn = QPushButton("Apply Filter")
        apply_btn.clicked.connect(self.apply_filter)
        layout.addWidget(apply_btn)
        layout.addStretch()
        return page

    def _build_histogram_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        open_hist_btn = QPushButton("Open Histogram Analysis Window")
        open_hist_btn.clicked.connect(self.open_histogram_analysis)
        export_hist_btn = QPushButton("Export Histogram Plot as PNG")
        export_hist_btn.clicked.connect(self.export_histogram_png)
        self.hist_stats_label = QLabel("Intensity stats will appear here.")
        self.hist_stats_label.setWordWrap(True)
        layout.addWidget(open_hist_btn)
        layout.addWidget(export_hist_btn)
        layout.addWidget(self.hist_stats_label)
        layout.addStretch()
        return page

    def _build_cv_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.cv_op = QComboBox()
        self.cv_op.addItems(
            [
                "Global Thresholding",
                "Inverse Thresholding",
                "Otsu Thresholding",
                "Adaptive Thresholding",
                "Sobel Edge Detection",
                "Canny Edge Detection",
                "Shi-Tomasi Corner Detection",
                "Erosion",
                "Dilation",
                "K-Means Segmentation",
                "Watershed Segmentation",
                "Count Objects (Contours)",
            ]
        )
        self.cv_param = QSpinBox()
        self.cv_param.setRange(2, 255)
        self.cv_param.setValue(127)
        form.addRow("CV Tool:", self.cv_op)
        form.addRow("Threshold / K:", self.cv_param)
        layout.addLayout(form)
        apply_btn = QPushButton("Run CV Tool")
        apply_btn.clicked.connect(self.apply_cv_tool)
        layout.addWidget(apply_btn)
        layout.addStretch()
        return page

    def _build_history_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.history_list = QListWidget()
        restore_btn = QPushButton("Restore Selected Step")
        restore_btn.clicked.connect(self.restore_selected_history)
        layout.addWidget(self.history_list)
        layout.addWidget(restore_btn)
        return page

    def _build_export_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.jpeg_quality_spin = QSpinBox()
        self.jpeg_quality_spin.setRange(1, 100)
        self.jpeg_quality_spin.setValue(int(self.prefs.get("default_jpeg_quality", 95)))
        form.addRow("JPEG Quality:", self.jpeg_quality_spin)
        layout.addLayout(form)
        save_btn = QPushButton("Save / Export Image")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self.save_image)
        print_btn = QPushButton("Print Image...")
        print_btn.clicked.connect(self.print_image)
        report_btn = QPushButton("Export Processing Report (.md)")
        report_btn.clicked.connect(self.export_report)
        self.export_info_label = QLabel("No export performed yet.")
        self.export_info_label.setWordWrap(True)
        layout.addWidget(save_btn)
        layout.addWidget(print_btn)
        layout.addWidget(report_btn)
        layout.addWidget(self.export_info_label)
        layout.addStretch()
        return page

    def _build_frequency_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.freq_op = QComboBox()
        self.freq_op.addItems(
            [
                "Magnitude Spectrum",
                "Phase Spectrum",
                "Ideal Low-Pass Filter (ILPF)",
                "Ideal High-Pass Filter (IHPF)",
                "Butterworth High-Pass Filter (BHPF)",
                "Gaussian High-Pass Filter (GHPF)",
            ]
        )
        self.freq_cutoff = QSpinBox()
        self.freq_cutoff.setRange(1, 500)
        self.freq_cutoff.setValue(30)
        self.freq_order = QSpinBox()
        self.freq_order.setRange(1, 10)
        self.freq_order.setValue(2)
        form.addRow("Operation:", self.freq_op)
        form.addRow("Cutoff (D0):", self.freq_cutoff)
        form.addRow("Order (n):", self.freq_order)
        layout.addLayout(form)
        apply_btn = QPushButton("Apply Frequency Filter")
        apply_btn.clicked.connect(self.apply_frequency_tool)
        lab_btn = QPushButton("Open Chapter 4 Frequency Lab (14 Tabs)")
        lab_btn.clicked.connect(
            lambda: FrequencyDomainWindow(self.history.current_image, self).exec()
        )
        layout.addWidget(apply_btn)
        layout.addWidget(lab_btn)
        layout.addStretch()
        return page

    def _build_restoration_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.rest_op = QComboBox()
        self.rest_op.addItems(
            [
                "Add Gaussian Noise",
                "Add Uniform Noise",
                "Add Speckle Noise",
                "Add Salt-and-Pepper Noise",
                "Add Random-Valued Impulse Noise",
                "Arithmetic Mean Filter",
                "Geometric Mean Filter",
                "Harmonic Mean Filter",
                "Contraharmonic Mean Filter (Q=1.5)",
                "Manual Gaussian Blur (NumPy)",
                "Estimate Noise Parameters",
                "Compute MSE & SNR vs Original",
            ]
        )
        self.rest_kernel = QSpinBox()
        self.rest_kernel.setRange(3, 11)
        self.rest_kernel.setSingleStep(2)
        self.rest_kernel.setValue(3)
        form.addRow("Operation:", self.rest_op)
        form.addRow("Filter Size:", self.rest_kernel)
        layout.addLayout(form)
        apply_btn = QPushButton("Run Restoration Tool")
        apply_btn.clicked.connect(self.apply_restoration_tool)
        self.rest_metrics_label = QLabel("Quality metrics appear here.")
        self.rest_metrics_label.setWordWrap(True)
        layout.addWidget(apply_btn)
        layout.addWidget(self.rest_metrics_label)
        layout.addStretch()
        return page

    def _build_pro_editing_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.pro_op = QComboBox()
        self.pro_op.addItems(
            [
                "Auto Enhance",
                "Auto White Balance",
                "Exposure (EV)",
                "Highlights",
                "Shadows",
                "Whites",
                "Blacks",
                "Tone Curve: S-Curve",
                "Temperature",
                "Tint",
                "Saturation",
                "Vibrance",
                "Unsharp Mask Sharpen",
                "Noise Reduction",
                "Vignette",
            ]
        )
        self.pro_val = QDoubleSpinBox()
        self.pro_val.setRange(-100.0, 100.0)
        self.pro_val.setSingleStep(0.1)
        self.pro_val.setValue(0.5)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(creative_effects.PRESET_NAMES)
        self.preset_intensity = QDoubleSpinBox()
        self.preset_intensity.setRange(0.0, 1.0)
        self.preset_intensity.setSingleStep(0.1)
        self.preset_intensity.setValue(1.0)
        form.addRow("Pro Tool:", self.pro_op)
        form.addRow("Value:", self.pro_val)
        form.addRow("Preset:", self.preset_combo)
        form.addRow("Intensity:", self.preset_intensity)
        layout.addLayout(form)
        apply_pro_btn = QPushButton("Apply Pro Adjustment")
        apply_pro_btn.clicked.connect(self.apply_pro_editing_tool)
        apply_preset_btn = QPushButton("Apply Preset")
        apply_preset_btn.clicked.connect(self.apply_pro_preset)
        layout.addWidget(apply_pro_btn)
        layout.addWidget(apply_preset_btn)
        layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Core State & Dirty Tracking
    # ------------------------------------------------------------------
    def _get_export_image(self):
        comp = self.layers.composite() if self.layers.layers else None
        if comp is not None:
            return comp
        return self.history.current_image

    def _require_image(self):
        img = self.history.current_image
        if img is None:
            QMessageBox.warning(self, "No Image", "Please open or create an image first.")
            return None
        return img

    def _active_layer_locked(self) -> bool:
        if not self.layers.layers:
            return False
        idx = self.layers.active_index
        if 0 <= idx < len(self.layers.layers) and self.layers.layers[idx].locked:
            QMessageBox.warning(
                self, "Layer Locked",
                f"Layer '{self.layers.layers[idx].name}' is locked. Unlock it to make edits."
            )
            return True
        return False

    def _run_quick(self, fn, name):
        img = self._require_image()
        if img is not None:
            self._commit_result(name, fn(img))

    def _commit_result(self, operation, result, parameters=None, respect_selection=True):
        if self._active_layer_locked():
            return
        base = self.history.current_image
        if (
            respect_selection
            and self.sel_only_chk.isChecked()
            and self.selection_mask is not None
            and base is not None
            and base.shape[:2] == result.shape[:2]
        ):
            result = selection.apply_with_mask(base, result, self.selection_mask)

        if self.layers.layers:
            idx = self.layers.active_index
            if 0 <= idx < len(self.layers.layers):
                # If dimensions changed (crop/resize/rotate/sample), update all layers safely
                if self.layers.layers[idx].image.shape[:2] != result.shape[:2]:
                    self.layers.set_background(result)
                else:
                    self.layers.update_layer_image(idx, result)
            else:
                self.layers.set_background(result)
        else:
            self.layers.set_background(result)

        comp = self.layers.composite() if len(self.layers.layers) > 1 else result
        snap = self.layers.snapshot()
        self.history.push(operation, comp if comp is not None else result, parameters, layers_snapshot=snap)
        self.dirty = True
        self.showing_before = False
        self._update_previews()
        self._refresh_dashboard()
        self._refresh_layers_list()
        self._update_title()
        self.status_label.setText(f"Applied: {operation}")

    def _update_title(self):
        name = os.path.basename(self.current_path) if self.current_path else "Untitled"
        star = "*" if self.dirty else ""
        if self.history.current_image is None:
            self.setWindowTitle("Mini Photo Shop - Professional & Academic Studio")
        else:
            self.setWindowTitle(f"{name}{star} - Mini Photo Shop")

    def _update_previews(self):
        if self.showing_before:
            curr = self.history.original_image
        else:
            curr = self._get_export_image()
        if curr is None:
            self.canvas.set_image(None)
            self.hist_stats_label.setText("Intensity stats will appear here.")
            self.dims_label.setText("Dimensions: -")
            return
        self.canvas.set_image(curr)
        self.hist_stats_label.setText(
            f"Min: {int(curr.min())} | Max: {int(curr.max())} | Mean: {float(curr.mean()):.2f}"
        )
        h, w = curr.shape[:2]
        mode = "Gray" if curr.ndim == 2 else ("BGRA" if curr.shape[2] == 4 else "BGR")
        self.dims_label.setText(f"{w} x {h} px ({mode})")

    # ------------------------------------------------------------------
    # Interactive Canvas Handlers (Crop, Selection, Drawing, Retouching)
    # ------------------------------------------------------------------
    def _apply_crop_rect(self, x, y, w, h):
        img = self._require_image()
        if img is None:
            return
        try:
            ih, iw = img.shape[:2]
            cx, cy, cw, ch = drawing.compute_aspect_crop_rect(iw, ih, x, y, w, h)
            res = geometric.crop_image(img, cx, cy, cw, ch)
            self.clear_selection()
            self._commit_result("Crop", res, {"x": cx, "y": cy, "w": cw, "h": ch}, respect_selection=False)
            self.canvas.fit_to_view()
        except Exception as err:
            QMessageBox.critical(self, "Crop Error", str(err))

    def _on_stroke_completed(self, tool, pts, meta):
        img = self._require_image()
        if img is None or not pts:
            return
        size = self.brush_size_spin.value()
        hardness = self.brush_hardness_spin.value() / 100.0
        fg = tuple(self.prefs.get("primary_color", [255, 140, 40]))
        bg = tuple(self.prefs.get("secondary_color", [255, 255, 255]))
        sel = self.selection_mask if self.sel_only_chk.isChecked() else None
        try:
            if tool == "brush":
                res = drawing.draw_brush_stroke(img, pts, color=fg, size=size, hardness=hardness, mask=sel)
                label = "Brush Stroke"
            elif tool == "pencil":
                res = drawing.draw_pencil_stroke(img, pts, color=fg, size=max(1, size // 3), mask=sel)
                label = "Pencil Stroke"
            elif tool == "eraser":
                res = drawing.erase_stroke(img, pts, color=bg, size=size, hardness=hardness, mask=sel)
                label = "Eraser Stroke"
            elif tool == "blur_brush":
                res = drawing.blur_brush_stroke(img, pts, size=size, hardness=hardness, mask=sel)
                label = "Blur Brush"
            elif tool == "sharpen_brush":
                res = drawing.sharpen_brush_stroke(img, pts, size=size, hardness=hardness, mask=sel)
                label = "Sharpen Brush"
            elif tool == "heal":
                self._set_busy(True, "Healing...")
                res = drawing.heal_stroke(img, pts, size=size, method="telea", radius=5, mask=sel)
                self._set_busy(False)
                label = "Heal Stroke"
            elif tool == "clone":
                src = meta.get("clone_source")
                if src is None:
                    QMessageBox.information(
                        self, "Clone Tool", "Alt+Click on the image first to pick a clone source point."
                    )
                    return
                res = drawing.clone_stamp_stroke(img, pts, src, pts[0], size=size, hardness=hardness, mask=sel)
                label = "Clone Stamp"
            else:
                return
            self._commit_result(label, res, {"size": size, "hardness": hardness}, respect_selection=False)
        except Exception as err:
            self._set_busy(False)
            QMessageBox.critical(self, "Drawing Error", str(err))

    def _on_shape_completed(self, tool, p1, p2, meta):
        img = self._require_image()
        if img is None:
            return
        fg = tuple(self.prefs.get("primary_color", [255, 140, 40]))
        bg = tuple(self.prefs.get("secondary_color", [255, 255, 255]))
        thick = max(1, self.brush_size_spin.value() // 4)
        filled = self.shape_fill_chk.isChecked()
        sel = self.selection_mask if self.sel_only_chk.isChecked() else None
        try:
            if tool == "gradient":
                res = drawing.draw_gradient(img, p1, p2, fg, bg, mask=sel)
                label = "Gradient"
            else:
                shape_map = {"rect": "rectangle", "ellipse": "ellipse", "line": "line", "arrow": "arrow"}
                st = shape_map[tool]
                res = drawing.draw_shape(img, st, p1, p2, color=fg, thickness=thick, filled=filled, mask=sel)
                label = f"Shape: {st.title()}"
            self._commit_result(label, res, respect_selection=False)
        except Exception as err:
            QMessageBox.critical(self, "Shape Error", str(err))

    def _on_canvas_point_clicked(self, tool, x, y):
        img = self._require_image()
        if img is None:
            return
        try:
            if tool == "select_color":
                seed = img[y, x]
                mask = selection.color_selection_mask(img, seed, tolerance=self.tolerance_spin.value())
                self.canvas.set_selection_mask(mask if np.any(mask > 0) else None)
                self._on_selection_updated(mask if np.any(mask > 0) else None)
                self.status_label.setText(f"Color selection at ({x}, {y}), tolerance={self.tolerance_spin.value()}")
            elif tool == "fill":
                fg = tuple(self.prefs.get("primary_color", [255, 140, 40]))
                sel = self.selection_mask if self.sel_only_chk.isChecked() else None
                res = drawing.flood_fill(img, x, y, fg, tolerance=self.tolerance_spin.value(), mask=sel)
                self._commit_result("Flood Fill", res, {"x": x, "y": y}, respect_selection=False)
            elif tool == "text":
                text, ok = QInputDialog.getText(self, "Add Text", "Enter text to draw:")
                if ok and text:
                    fg = tuple(self.prefs.get("primary_color", [255, 140, 40]))
                    scale = max(0.5, self.brush_size_spin.value() / 16.0)
                    thick = max(1, int(round(scale * 2)))
                    sel = self.selection_mask if self.sel_only_chk.isChecked() else None
                    res = drawing.draw_text(img, text, (x, y), font_scale=scale, color=fg, thickness=thick, mask=sel)
                    self._commit_result("Add Text", res, {"text": text}, respect_selection=False)
        except Exception as err:
            QMessageBox.critical(self, "Tool Error", str(err))

    # ------------------------------------------------------------------
    # View, Selection & Dialog Actions
    # ------------------------------------------------------------------
    def toggle_before_after(self):
        if self.history.original_image is None:
            return
        self.showing_before = not self.showing_before
        self._update_previews()
        self.status_label.setText(
            "Viewing: Original (Before)" if self.showing_before else "Viewing: Edited (After)"
        )

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def toggle_grid(self):
        val = self.grid_action.isChecked()
        self.prefs["show_grid"] = val
        self.canvas.set_grid_visible(val)
        save_preferences(self.prefs)

    def toggle_rulers(self):
        val = self.ruler_action.isChecked()
        self.prefs["show_rulers"] = val
        self.canvas.set_rulers_visible(val)
        save_preferences(self.prefs)

    def _add_h_guide(self):
        img = self._require_image()
        if img is None:
            return
        val, ok = QInputDialog.getInt(self, "Horizontal Guide", "Y position (px):", img.shape[0] // 2, 0, img.shape[0])
        if ok:
            self.canvas.add_guide("h", val)

    def _add_v_guide(self):
        img = self._require_image()
        if img is None:
            return
        val, ok = QInputDialog.getInt(self, "Vertical Guide", "X position (px):", img.shape[1] // 2, 0, img.shape[1])
        if ok:
            self.canvas.add_guide("v", val)

    def toggle_theme(self):
        new_theme = "light" if self.prefs.get("theme", "dark") == "dark" else "dark"
        self._apply_theme(new_theme)
        save_preferences(self.prefs)
        self.status_label.setText(f"Theme switched to {new_theme.title()}.")

    def invert_selection(self):
        if self.selection_mask is None:
            return
        inv = selection.invert_selection_mask(self.selection_mask)
        self.canvas.set_selection_mask(inv if np.any(inv > 0) else None)
        self._on_selection_updated(inv if np.any(inv > 0) else None)

    def clear_selection(self):
        self.canvas.clear_selection()
        self.selection_mask = None
        self.sel_label.setText("Sel: None")

    def open_custom_crop(self):
        img = self._require_image()
        if img is None:
            return
        h, w = img.shape[:2]
        dlg = CustomCropDialog(w, h, self, initial_rect=self.canvas.get_crop_rect())
        if dlg.exec():
            self._apply_crop_rect(*dlg.get_rect())

    def open_straighten(self):
        img = self._require_image()
        if img is None:
            return
        dlg = StraightenDialog(self)
        if dlg.exec():
            angle = dlg.get_angle()
            if abs(angle) > 0.01:
                self._commit_result("Straighten", geometric.rotate_image(img, angle), {"angle": angle}, respect_selection=False)

    def open_preferences(self):
        dlg = PreferencesDialog(self.prefs, self)
        if dlg.exec():
            self.prefs = dlg.get_preferences()
            save_preferences(self.prefs)
            self._apply_theme(self.prefs["theme"])
            self._apply_view_prefs()
            self.jpeg_quality_spin.setValue(int(self.prefs.get("default_jpeg_quality", 95)))
            self._configure_autosave()
            self.status_label.setText("Preferences saved.")

    # ------------------------------------------------------------------
    # File Management (New, Open, Drag/Drop, Save, Close, Copy/Paste, Print)
    # ------------------------------------------------------------------
    def _confirm_discard_if_dirty(self, action_name="continue") -> bool:
        if not self.dirty or self.history.current_image is None:
            return True
        ans = QMessageBox.question(
            self,
            "Unsaved Changes",
            f"You have unsaved changes. Save before you {action_name}?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if ans == QMessageBox.Save:
            return self.quick_save()
        return ans == QMessageBox.Discard

    def new_image(self):
        if not self._confirm_discard_if_dirty("create a new image"):
            return
        dlg = NewImageDialog(self)
        if dlg.exec():
            w, h, color, channels = dlg.get_values()
            img = drawing.create_blank_image(w, h, color=color, channels=channels)
            self.current_path = None
            self.current_project_path = None
            self.layers.set_background(img)
            self.history.set_original(img, layers_snapshot=self.layers.snapshot())
            self.clear_selection()
            self.dirty = False
            self.showing_before = False
            self._update_previews()
            self.canvas.fit_to_view()
            self._refresh_dashboard()
            self._refresh_layers_list()
            self._update_title()
            self.status_label.setText(f"Created new image ({w}x{h}).")

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            self._load_image_from_path(path)

    def _load_image_from_path(self, path: str):
        if not path:
            return
        if not os.path.isfile(path):
            ans = QMessageBox.warning(
                self,
                "File Not Found",
                f"The file could not be found:\n{path}\n\nRemove it from Recent Files?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans == QMessageBox.Yes:
                self.prefs["recent_files"] = [
                    p for p in self.prefs.get("recent_files", [])
                    if os.path.normpath(p) != os.path.normpath(path)
                ]
                save_preferences(self.prefs)
                self._refresh_recent_menus()
            return
        if not self._confirm_discard_if_dirty("open another image"):
            return
        try:
            self._set_busy(True, "Loading image...")
            img = image_io.load_image(path)
            img = image_io.resize_if_too_large(img, max_dimension=1920)
            self.current_path = path
            self.current_project_path = None
            self.layers.set_background(img)
            self.history.set_original(img, layers_snapshot=self.layers.snapshot())
            self.clear_selection()
            self.dirty = False
            self.showing_before = False
            add_recent_file(self.prefs, path)
            self._refresh_recent_menus()
            props = image_properties.get_image_properties(img, path)
            self.upload_props_label.setText(
                f"Dimensions: {props['dimensions']}\n"
                f"Color Mode: {props['color_mode']}\n"
                f"BPP: {props['bits_per_pixel']} | L: {props['gray_levels']}\n"
                f"Size: {props['file_size_kb']} KB"
            )
            self._update_previews()
            self.canvas.fit_to_view()
            self._refresh_dashboard()
            self._refresh_layers_list()
            self._update_title()
            self.status_label.setText(f"Loaded: {os.path.basename(path)}")
        except Exception as err:
            QMessageBox.critical(self, "Load Error", str(err))
        finally:
            self._set_busy(False)

    def _refresh_recent_menus(self):
        self.recent_menu.clear()
        self.recent_list.clear()
        recents = self.prefs.get("recent_files", [])
        if not recents:
            empty = self.recent_menu.addAction("(No recent files)")
            empty.setEnabled(False)
            return
        for p in recents:
            act = self.recent_menu.addAction(os.path.basename(p))
            act.setToolTip(p)
            act.triggered.connect(lambda _, fp=p: self._load_image_from_path(fp))
            self.recent_list.addItem(p)
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear Recent Files", self._clear_recent_files)

    def _clear_recent_files(self):
        self.prefs["recent_files"] = []
        save_preferences(self.prefs)
        self._refresh_recent_menus()

    def quick_save(self) -> bool:
        img = self._get_export_image()
        if img is None:
            QMessageBox.warning(self, "No Image", "Please open or create an image first.")
            return False
        if self.current_path and os.path.splitext(self.current_path)[1].lower() in image_io.SUPPORTED_FORMATS:
            try:
                info = export_image(
                    self.current_path, img,
                    jpeg_quality=self.jpeg_quality_spin.value(),
                    original_file_path=self.current_path,
                )
                self.last_export_info = info
                self.dirty = False
                clear_recovery()
                self._update_title()
                self.status_label.setText(f"Saved: {os.path.basename(self.current_path)}")
                return True
            except Exception as err:
                QMessageBox.critical(self, "Save Error", str(err))
                return False
        return self.save_image()

    def save_image(self) -> bool:
        img = self._get_export_image()
        if img is None:
            QMessageBox.warning(self, "No Image", "Please open or create an image first.")
            return False
        default_name = os.path.basename(self.current_path) if self.current_path else "processed.png"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save / Export Image",
            default_name,
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)",
        )
        if not path:
            return False
        if not os.path.splitext(path)[1]:
            if "JPEG" in selected_filter:
                path += ".jpg"
            elif "BMP" in selected_filter:
                path += ".bmp"
            else:
                path += ".png"
        try:
            self._set_busy(True, "Exporting image...")
            info = export_image(
                path,
                img,
                jpeg_quality=self.jpeg_quality_spin.value(),
                original_file_path=self.current_path,
            )
            self.last_export_info = info
            self.current_path = path
            self.dirty = False
            clear_recovery()
            add_recent_file(self.prefs, path)
            self._refresh_recent_menus()
            self._update_title()
            self.export_info_label.setText(
                f"Format: {info['format']}\n"
                f"Original: {info['original_size_bytes']} B\n"
                f"Exported: {info['exported_size_bytes']} B\n"
                f"Diff: {info['size_difference_bytes']} B"
            )
            self.status_label.setText(f"Exported: {os.path.basename(path)}")
            return True
        except Exception as err:
            QMessageBox.critical(self, "Export Error", str(err))
            return False
        finally:
            self._set_busy(False)

    def close_image(self):
        if self.history.current_image is None:
            return
        if not self._confirm_discard_if_dirty("close the image"):
            return
        self.history = HistoryManager()
        self.layers = LayerStack()
        self.current_path = None
        self.current_project_path = None
        self.dirty = False
        self.clear_selection()
        self._update_previews()
        self._refresh_dashboard()
        self._refresh_layers_list()
        self._update_title()
        self.status_label.setText("Image closed.")

    def duplicate_image(self):
        img = self._require_image()
        if img is None:
            return
        dup = MiniPhotoShop(initial_image=img.copy(), check_recovery=False)
        dup.setWindowTitle("Duplicate - Mini Photo Shop")
        dup.show()
        self._duplicate_windows.append(dup)
        self.status_label.setText("Opened duplicate image in a new window.")

    def copy_image(self):
        img = self._get_export_image()
        if img is None:
            return
        QApplication.clipboard().setImage(_numpy_to_qimage(img))
        self.status_label.setText("Image copied to clipboard.")

    def paste_image(self):
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            QMessageBox.information(self, "Clipboard", "No image found in clipboard.")
            return
        if not self._confirm_discard_if_dirty("paste a new image"):
            return
        arr = _qimage_to_numpy(qimg)
        arr = image_io.resize_if_too_large(arr, max_dimension=1920)
        self.current_path = None
        self.layers.set_background(arr)
        self.history.set_original(arr, layers_snapshot=self.layers.snapshot())
        self.clear_selection()
        self.dirty = True
        self._update_previews()
        self.canvas.fit_to_view()
        self._refresh_dashboard()
        self._refresh_layers_list()
        self._update_title()
        self.status_label.setText("Pasted image from clipboard.")

    def print_image(self):
        img = self._get_export_image()
        if img is None:
            QMessageBox.warning(self, "No Image", "Please open or create an image first.")
            return
        printer = QPrinter(QPrinter.HighResolution)
        dlg = QPrintDialog(printer, self)
        if dlg.exec() == QPrintDialog.Accepted:
            qimg = _numpy_to_qimage(img)
            painter = QPainter(printer)
            rect = painter.viewport()
            size = qimg.size()
            size.scale(rect.size(), Qt.KeepAspectRatio)
            painter.setViewport(rect.x(), rect.y(), size.width(), size.height())
            painter.setWindow(qimg.rect())
            painter.drawImage(0, 0, qimg)
            painter.end()
            self.status_label.setText("Image sent to printer.")

    # ------------------------------------------------------------------
    # Project Management, Autosave & Recovery
    # ------------------------------------------------------------------
    def _configure_autosave(self):
        self.autosave_timer.stop()
        if self.prefs.get("autosave_enabled", True):
            interval_ms = max(15, int(self.prefs.get("autosave_interval_sec", 60))) * 1000
            self.autosave_timer.start(interval_ms)

    def _autosave_tick(self):
        if self.dirty and self.layers.layers:
            try:
                save_recovery(
                    self.layers,
                    {"source_path": self.current_path, "project_path": self.current_project_path},
                )
            except Exception:
                pass

    def _check_crash_recovery(self):
        try:
            recovered = load_recovery()
        except Exception:
            clear_recovery()
            return
        if recovered is None:
            return
        ans = QMessageBox.question(
            self,
            "Recover Unsaved Session",
            "An autosaved recovery file was found. Restore it now?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ans == QMessageBox.Yes:
            stack, meta = recovered
            self.layers = stack
            comp = self.layers.composite()
            if comp is not None:
                self.history.set_original(comp)
                self.current_path = meta.get("source_path")
                self.current_project_path = meta.get("project_path")
                self.dirty = True
                self._update_previews()
                self.canvas.fit_to_view()
                self._refresh_layers_list()
                self._refresh_dashboard()
                self._update_title()
                self.status_label.setText("Recovered autosaved session.")
        else:
            clear_recovery()

    def save_mps_project(self):
        if not self.layers.layers:
            QMessageBox.warning(self, "No Project", "Open an image first.")
            return
        default = self.current_project_path or "project.mps"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Mini Photo Shop Project", default, "MPS Project (*.mps)"
        )
        if not path:
            return
        try:
            saved = save_project(
                path,
                self.layers,
                {"source_path": self.current_path},
                history_manager=self.history,
            )
            self.current_project_path = saved
            self.dirty = False
            clear_recovery()
            record_recent_project(saved)
            self._update_title()
            self.status_label.setText(f"Saved project: {os.path.basename(saved)}")
        except Exception as err:
            QMessageBox.critical(self, "Project Save Error", str(err))

    def open_mps_project(self):
        if not self._confirm_discard_if_dirty("open a project"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Mini Photo Shop Project", "", "MPS Project (*.mps)"
        )
        if not path:
            return
        try:
            stack, meta = load_project(path)
            self.layers = stack
            self.current_project_path = path
            self.current_path = meta.get("source_path")
            comp = self.layers.composite()
            if comp is not None:
                self.history.set_original(comp)
                self._update_previews()
                self.canvas.fit_to_view()
            self.dirty = False
            record_recent_project(path)
            self._refresh_layers_list()
            self._refresh_dashboard()
            self._update_title()
            self.status_label.setText(f"Opened project: {os.path.basename(path)}")
        except Exception as err:
            QMessageBox.critical(self, "Project Error", str(err))

    def closeEvent(self, event):
        if self._confirm_discard_if_dirty("exit"):
            clear_recovery()
            event.accept()
        else:
            event.ignore()

    # ------------------------------------------------------------------
    # Dashboard, History & Layers
    # ------------------------------------------------------------------
    def _refresh_dashboard(self):
        curr = self.history.current_image
        if curr is None:
            self.dash_info_label.setText("No image loaded.")
            return
        props = image_properties.get_image_properties(curr, self.current_path)
        self.dash_info_label.setText(
            f"Dimensions: {props['dimensions']}\n"
            f"Color Mode: {props['color_mode']}\n"
            f"Operations: {self.history.operation_count}\n"
            f"Last: {self.history.last_operation}"
        )

    def _refresh_history_list(self):
        self.history_list.clear()
        for item in self.history.get_history_summary():
            marker = " <-- current" if item["active"] else ""
            self.history_list.addItem(f"Step {item['step']}: {item['operation']}{marker}")

    def _refresh_layers_list(self):
        self.layers_list.blockSignals(True)
        self.layers_list.clear()
        for layer in reversed(self.layers.layers):
            vis = "[V]" if layer.visible else "[ ]"
            lock = " [L]" if layer.locked else ""
            mode = f" {layer.blend_mode}" if layer.blend_mode != "Normal" else ""
            self.layers_list.addItem(f"{vis}{lock} {layer.name}{mode} ({int(layer.opacity * 100)}%)")
        if self.layers.layers and 0 <= self.layers.active_index < len(self.layers.layers):
            row = len(self.layers.layers) - 1 - self.layers.active_index
            self.layers_list.setCurrentRow(row)
            active = self.layers.layers[self.layers.active_index]
            self.opacity_slider.blockSignals(True)
            self.opacity_slider.setValue(int(active.opacity * 100))
            self.opacity_slider.blockSignals(False)
            self.blend_combo.blockSignals(True)
            self.blend_combo.setCurrentText(active.blend_mode)
            self.blend_combo.blockSignals(False)
        self.layers_list.blockSignals(False)

    def _on_layer_selected(self, row):
        if row >= 0 and self.layers.layers:
            idx = len(self.layers.layers) - 1 - row
            if 0 <= idx < len(self.layers.layers):
                self.layers.active_index = idx
                self.opacity_slider.blockSignals(True)
                self.opacity_slider.setValue(int(self.layers.layers[idx].opacity * 100))
                self.opacity_slider.blockSignals(False)
                self.blend_combo.blockSignals(True)
                self.blend_combo.setCurrentText(self.layers.layers[idx].blend_mode)
                self.blend_combo.blockSignals(False)

    def _toggle_layer_visibility(self):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        self.layers.set_visibility(idx, not self.layers.layers[idx].visible)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    def _move_layer_up(self):
        if not self.layers.layers:
            return
        self.layers.move_up(self.layers.active_index)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    def _move_layer_down(self):
        if not self.layers.layers:
            return
        self.layers.move_down(self.layers.active_index)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    def _on_layer_opacity_changed(self, value):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        if self.layers.layers[idx].locked:
            self.opacity_slider.blockSignals(True)
            self.opacity_slider.setValue(int(self.layers.layers[idx].opacity * 100))
            self.opacity_slider.blockSignals(False)
            return
        self.layers.set_opacity(idx, value / 100.0)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    def _duplicate_active_layer(self):
        if not self.layers.layers:
            return
        self.layers.duplicate_layer(self.layers.active_index)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    def _rename_active_layer(self):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        if self._active_layer_locked():
            return
        cur_name = self.layers.layers[idx].name
        name, ok = QInputDialog.getText(self, "Rename Layer", "New layer name:", text=cur_name)
        if ok and name.strip():
            self.layers.rename_layer(idx, name.strip())
            self.dirty = True
            self._refresh_layers_list()
            self._update_title()

    def _toggle_layer_lock(self):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        new_state = not self.layers.layers[idx].locked
        self.layers.set_locked(idx, new_state)
        self._refresh_layers_list()
        self.status_label.setText(
            f"Layer '{self.layers.layers[idx].name}' {'locked' if new_state else 'unlocked'}."
        )

    def _delete_active_layer(self):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        try:
            self.layers.remove_layer(idx)
            self.dirty = True
            self._refresh_layers_list()
            self._update_previews()
            self._update_title()
        except ValueError as err:
            QMessageBox.warning(self, "Cannot Delete Layer", str(err))

    def _on_blend_mode_changed(self, mode):
        if not self.layers.layers:
            return
        idx = self.layers.active_index
        if self.layers.layers[idx].locked:
            self.blend_combo.blockSignals(True)
            self.blend_combo.setCurrentText(self.layers.layers[idx].blend_mode)
            self.blend_combo.blockSignals(False)
            return
        self.layers.set_blend_mode(idx, mode)
        self.dirty = True
        self._refresh_layers_list()
        self._update_previews()
        self._update_title()

    # ------------------------------------------------------------------
    # Existing Image Processing & Academic Actions
    # ------------------------------------------------------------------
    def convert_grayscale(self):
        img = self._require_image()
        if img is not None:
            self._commit_result("Convert to Grayscale", image_io.convert_to_grayscale(img))

    def _restore_history_layers(self, fallback_img):
        snap = self.history.current_layers_snapshot
        if snap is not None:
            self.layers.restore_snapshot(snap)
        else:
            self.layers.set_background(fallback_img)

    def undo_action(self):
        if self.history.can_undo():
            res = self.history.undo()
            self._restore_history_layers(res)
            self.dirty = self.history.operation_count > 0
            self.showing_before = False
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()
            self._refresh_layers_list()
            self._update_title()

    def redo_action(self):
        if self.history.can_redo():
            res = self.history.redo()
            self._restore_history_layers(res)
            self.dirty = True
            self.showing_before = False
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()
            self._refresh_layers_list()
            self._update_title()

    def reset_image(self):
        if self.history.original_image is None:
            return
        if self.prefs.get("confirm_destructive", True) and self.history.operation_count > 0:
            ans = QMessageBox.question(
                self, "Confirm Reset", "Reset image back to the original?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
        res = self.history.reset_to_original()
        self._restore_history_layers(res)
        self.clear_selection()
        self.dirty = False
        self.showing_before = False
        self._update_previews()
        self._refresh_dashboard()
        self._refresh_history_list()
        self._refresh_layers_list()
        self._update_title()

    def restore_selected_history(self):
        row = self.history_list.currentRow()
        if row >= 0:
            res = self.history.restore_step(row)
            self._restore_history_layers(res)
            self.dirty = row > 0
            self.showing_before = False
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()
            self._refresh_layers_list()
            self._update_title()

    def apply_editor_operation(self):
        img = self._require_image()
        if img is None:
            return
        op = self.editor_op.currentText()
        val = self.editor_param.value()
        w, h = self.editor_width.value(), self.editor_height.value()
        try:
            if op == "Resize (Nearest)":
                res = geometric.resize_image(img, w, h, "nearest")
            elif op == "Resize (Bilinear)":
                res = geometric.resize_image(img, w, h, "bilinear")
            elif op == "Resize (Bicubic)":
                res = geometric.resize_image(img, w, h, "bicubic")
            elif op == "Spatial Sampling":
                res = geometric.reduce_sampling(img, max(2, int(val)))
            elif op == "Gray-Level Quantization":
                res = geometric.quantize_image(img, max(2, min(256, int(val))))
            elif op == "Rotate":
                res = geometric.rotate_image(img, val)
            elif op == "Flip Horizontal":
                res = geometric.flip_image(img, "horizontal")
            elif op == "Flip Vertical":
                res = geometric.flip_image(img, "vertical")
            elif op.startswith("Color Space: "):
                res = color_ops.convert_color_space(img, op.replace("Color Space: ", ""))
            elif op == "Brightness":
                res = color_ops.adjust_brightness(img, int(val))
            elif op == "Contrast":
                res = color_ops.adjust_contrast(img, float(val))
            else:
                return
            self._commit_result(op, res, {"param": val})
        except Exception as err:
            QMessageBox.critical(self, "Editor Error", str(err))

    def apply_enhancement(self):
        img = self._require_image()
        if img is None:
            return
        op = self.enhance_op.currentText()
        try:
            if op == "Image Negative":
                res = transformations.negative(img)
            elif op == "Log Transformation":
                res = transformations.log_transform(img)
            elif op == "Gamma Transformation":
                res = transformations.gamma_transform(img, self.gamma_spin.value())
            elif op == "Histogram Equalization":
                res = histogram.equalize_histogram(img)
            else:
                return
            self._commit_result(op, res)
        except Exception as err:
            QMessageBox.critical(self, "Enhancement Error", str(err))

    def apply_filter(self):
        img = self._require_image()
        if img is None:
            return
        op = self.filter_op.currentText()
        k = self.kernel_spin.value()
        border = self.border_combo.currentText()
        try:
            self._set_busy(True, f"Applying {op}...")
            if op == "Mean Filter":
                res = spatial_filters.mean_filter(img, k, border)
            elif op == "Gaussian Filter":
                res = spatial_filters.gaussian_filter(img, k, border)
            elif op == "Median Filter":
                res = spatial_filters.median_filter(img, k, border)
            elif op == "Salt-and-Pepper Noise":
                res = spatial_filters.add_salt_and_pepper_noise(img)
            elif op == "Sharpen Image":
                res = spatial_filters.sharpen_image(img)
            else:
                return
            self._commit_result(op, res, {"kernel": k, "border": border})
        except Exception as err:
            QMessageBox.critical(self, "Filter Error", str(err))
        finally:
            self._set_busy(False)

    def open_histogram_analysis(self):
        img = self._require_image()
        if img is None:
            return
        orig = self.history.original_image
        orig_gray = image_io.convert_to_grayscale(orig) if orig.ndim == 3 else orig
        curr_gray = image_io.convert_to_grayscale(img) if img.ndim == 3 else img
        HistogramWindow(orig_gray, self, processed_image=curr_gray).exec()

    def export_histogram_png(self):
        img = self._require_image()
        if img is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Histogram Plot", "histogram.png", "PNG (*.png)"
        )
        if not path:
            return
        gray = image_io.convert_to_grayscale(img) if img.ndim == 3 else img
        fig = histogram_visualization.plot_histogram(gray)
        try:
            fig.savefig(path)
        finally:
            plt.close(fig)
        QMessageBox.information(self, "Saved", f"Histogram saved to {path}")

    def apply_cv_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.cv_op.currentText()
        p = self.cv_param.value()
        try:
            self._set_busy(True, f"Running {op}...")
            if op == "Global Thresholding":
                res = cv_tools.global_threshold(img, p)
            elif op == "Inverse Thresholding":
                res = cv_tools.inverse_threshold(img, p)
            elif op == "Otsu Thresholding":
                res = cv_tools.otsu_threshold(img)
            elif op == "Adaptive Thresholding":
                res = cv_tools.adaptive_threshold(img)
            elif op == "Sobel Edge Detection":
                res = cv_tools.sobel_edges(img)
            elif op == "Canny Edge Detection":
                res = cv_tools.canny_edges(img)
            elif op == "Shi-Tomasi Corner Detection":
                res = cv_tools.shi_tomasi_corners(img)
            elif op == "Erosion":
                res = cv_tools.erode_image(img)
            elif op == "Dilation":
                res = cv_tools.dilate_image(img)
            elif op == "K-Means Segmentation":
                res = cv_tools.kmeans_segmentation(img, k=max(2, min(10, p)))
            elif op == "Watershed Segmentation":
                res = cv_tools.watershed_segmentation(img)
            elif op == "Count Objects (Contours)":
                res, count = cv_tools.count_objects_contours(img)
                QMessageBox.information(self, "Object Count", f"Detected objects: {count}")
            else:
                return
            self._commit_result(op, res)
        except Exception as err:
            QMessageBox.critical(self, "CV Tool Error", str(err))
        finally:
            self._set_busy(False)

    def export_report(self):
        img = self._require_image()
        if img is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Report", "processing_report.md", "Markdown (*.md)"
        )
        if not path:
            return
        props = image_properties.get_image_properties(img, self.current_path)
        export_processing_report(
            path, props, self.history.get_history_summary(), export_info=self.last_export_info
        )
        QMessageBox.information(self, "Saved", f"Report saved to {path}")

    def apply_frequency_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.freq_op.currentText()
        d0 = self.freq_cutoff.value()
        n = self.freq_order.value()
        try:
            self._set_busy(True, f"Computing {op}...")
            if op == "Magnitude Spectrum":
                res = frequency_domain.magnitude_spectrum(img)
            elif op == "Phase Spectrum":
                res = frequency_domain.phase_spectrum(img)
            elif op == "Ideal Low-Pass Filter (ILPF)":
                res = frequency_domain.apply_frequency_filter(
                    img, frequency_domain.ideal_lowpass_filter(img.shape, d0)
                )
            elif op == "Ideal High-Pass Filter (IHPF)":
                res = frequency_domain.apply_frequency_filter(
                    img, frequency_domain.ideal_highpass_filter(img.shape, d0)
                )
            elif op == "Butterworth High-Pass Filter (BHPF)":
                res = frequency_domain.apply_frequency_filter(
                    img, frequency_domain.butterworth_highpass_filter(img.shape, d0, n)
                )
            elif op == "Gaussian High-Pass Filter (GHPF)":
                res = frequency_domain.apply_frequency_filter(
                    img, frequency_domain.gaussian_highpass_filter(img.shape, d0)
                )
            else:
                return
            self._commit_result(op, res, {"D0": d0, "order": n})
        except Exception as err:
            QMessageBox.critical(self, "Frequency Domain Error", str(err))
        finally:
            self._set_busy(False)

    def apply_restoration_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.rest_op.currentText()
        k = self.rest_kernel.value()
        try:
            self._set_busy(True, f"Running {op}...")
            if op == "Add Gaussian Noise":
                res = noise_models.add_gaussian_noise(img)
            elif op == "Add Uniform Noise":
                res = noise_models.add_uniform_noise(img)
            elif op == "Add Speckle Noise":
                res = noise_models.add_speckle_noise(img)
            elif op == "Add Salt-and-Pepper Noise":
                res = noise_models.add_salt_and_pepper_noise(img)
            elif op == "Add Random-Valued Impulse Noise":
                res = noise_models.add_random_valued_impulse_noise(img)
            elif op == "Arithmetic Mean Filter":
                res = restoration.arithmetic_mean_filter(img, k)
            elif op == "Geometric Mean Filter":
                res = restoration.geometric_mean_filter(img, k)
            elif op == "Harmonic Mean Filter":
                res = restoration.harmonic_mean_filter(img, k)
            elif op == "Contraharmonic Mean Filter (Q=1.5)":
                res = restoration.contraharmonic_mean_filter(img, k, q=1.5)
            elif op == "Manual Gaussian Blur (NumPy)":
                res = restoration.manual_gaussian_blur(img, k, sigma=1.0)
            elif op == "Estimate Noise Parameters":
                g = noise_models.estimate_gaussian_parameters(img)
                r = noise_models.estimate_rayleigh_scale(img)
                self.rest_metrics_label.setText(
                    f"Gaussian Mean: {g['mean']:.2f} | Robust σ: {g['robust_sigma']:.2f}\n"
                    f"Rayleigh σ (MLE): {r['sigma_mle']:.2f}"
                )
                return
            elif op == "Compute MSE & SNR vs Original":
                orig = self.history.original_image
                mse = quality_metrics.calculate_mse(orig, img)
                snr = quality_metrics.calculate_snr(orig, img)
                self.rest_metrics_label.setText(f"MSE: {mse:.4f} | SNR: {snr:.2f} dB")
                return
            else:
                return
            self._commit_result(op, res, {"filter_size": k})
        except Exception as err:
            QMessageBox.critical(self, "Restoration Error", str(err))
        finally:
            self._set_busy(False)

    def apply_pro_editing_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.pro_op.currentText()
        val = self.pro_val.value()
        try:
            self._set_busy(True, f"Applying {op}...")
            if op == "Auto Enhance":
                res = creative_effects.auto_enhance(img)
            elif op == "Auto White Balance":
                res = color_adjustments.auto_white_balance(img)
            elif op == "Exposure (EV)":
                res = tone_adjustments.adjust_exposure(img, val)
            elif op == "Highlights":
                res = tone_adjustments.adjust_highlights_shadows(img, highlights=val)
            elif op == "Shadows":
                res = tone_adjustments.adjust_highlights_shadows(img, shadows=val)
            elif op == "Whites":
                res = tone_adjustments.adjust_whites_blacks(img, whites=val)
            elif op == "Blacks":
                res = tone_adjustments.adjust_whites_blacks(img, blacks=val)
            elif op == "Tone Curve: S-Curve":
                res = tone_adjustments.apply_tone_curve(
                    img, [(0, 0), (64, 48), (128, 128), (192, 210), (255, 255)]
                )
            elif op == "Temperature":
                res = color_adjustments.adjust_temperature_tint(img, temp=val)
            elif op == "Tint":
                res = color_adjustments.adjust_temperature_tint(img, tint=val)
            elif op == "Saturation":
                res = color_adjustments.adjust_saturation(img, max(0.0, val))
            elif op == "Vibrance":
                res = color_adjustments.adjust_vibrance(img, val)
            elif op == "Unsharp Mask Sharpen":
                res = detail_and_perspective.unsharp_mask(img, amount=max(0.1, val))
            elif op == "Noise Reduction":
                res = detail_and_perspective.reduce_noise(
                    img, luminance_strength=max(1.0, abs(val)), color_strength=max(1.0, abs(val))
                )
            elif op == "Vignette":
                res = creative_effects.apply_vignette(img, intensity=max(0.0, min(1.0, val)))
            else:
                return
            self._commit_result(op, res, {"value": val})
        except Exception as err:
            QMessageBox.critical(self, "Pro Editing Error", str(err))
        finally:
            self._set_busy(False)

    def apply_pro_preset(self):
        img = self._require_image()
        if img is None:
            return
        name = self.preset_combo.currentText()
        intensity = self.preset_intensity.value()
        try:
            res = creative_effects.apply_preset(img, name, intensity=intensity)
            self._commit_result(f"Preset: {name}", res, {"intensity": intensity})
        except Exception as err:
            QMessageBox.critical(self, "Preset Error", str(err))


if __name__ == "__main__":
    application = QApplication(sys.argv)
    window = MiniPhotoShop()
    window.show()
    sys.exit(application.exec())
