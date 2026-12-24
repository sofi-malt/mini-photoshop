import os
import sys
import cv2
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core import (
    color_ops,
    cv_tools,
    frequency_domain,
    geometric,
    histogram,
    histogram_visualization,
    image_io,
    image_properties,
    noise_models,
    quality_metrics,
    restoration,
    spatial_filters,
    transformations,
)
from app.services.export_service import export_image, export_processing_report
from app.services.history_manager import HistoryManager
from app.ui.histogram_window import HistogramWindow
from app.ui.learning_center import LearningCenterWidget


class MiniPhotoShop(QMainWindow):
    """Main desktop application window for Mini Photo Shop."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mini Photo Shop - Computer Vision Learning System")
        self.resize(1400, 900)

        self.history = HistoryManager()
        self.current_path = None
        self.recent_files = []
        self.last_export_info = None

        self._build_ui()
        self._refresh_dashboard()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        # Left navigation sidebar
        self.nav_list = QListWidget()
        self.nav_list.setFixedWidth(210)
        self.nav_list.addItems(
            [
                "1. Home / Dashboard",
                "2. Image Upload",
                "3. Photo Editor",
                "4. Image Enhancement",
                "5. Filters & Effects",
                "6. Histogram Analysis",
                "7. Computer Vision Tools",
                "8. Image History",
                "9. Export & Save",
                "10. Frequency Domain (Ch 4)",
                "11. Image Restoration (Ch 5)",
                "12. Learning Center",
            ]
        )
        self.nav_list.setCurrentRow(0)
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        root_layout.addWidget(self.nav_list)

        # Center stacked module pages
        self.pages = QStackedWidget()
        self.pages.setFixedWidth(420)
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
        root_layout.addWidget(self.pages)

        # Right side: Original vs Processed preview
        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)

        top_bar = QHBoxLayout()
        undo_btn = QPushButton("Undo")
        undo_btn.clicked.connect(self.undo_action)
        redo_btn = QPushButton("Redo")
        redo_btn.clicked.connect(self.redo_action)
        reset_btn = QPushButton("Reset to Original")
        reset_btn.clicked.connect(self.reset_image)
        top_bar.addWidget(undo_btn)
        top_bar.addWidget(redo_btn)
        top_bar.addWidget(reset_btn)
        preview_layout.addLayout(top_bar)

        images_row = QHBoxLayout()
        self.original_label = QLabel("Original Image")
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(340, 340)
        self.original_label.setStyleSheet(
            "border: 1px solid #bbb; background: #fafafa;"
        )

        self.processed_label = QLabel("Processed Image")
        self.processed_label.setAlignment(Qt.AlignCenter)
        self.processed_label.setMinimumSize(340, 340)
        self.processed_label.setStyleSheet(
            "border: 1px solid #bbb; background: #fafafa;"
        )

        images_row.addWidget(self.original_label)
        images_row.addWidget(self.processed_label)
        preview_layout.addLayout(images_row)

        self.status_label = QLabel("Ready. Open an image to begin.")
        preview_layout.addWidget(self.status_label)
        root_layout.addWidget(preview_panel, stretch=1)

    def _on_nav_changed(self, index):
        self.pages.setCurrentIndex(index)
        if index == 0:
            self._refresh_dashboard()
        elif index == 7:
            self._refresh_history_list()

    # ------------------------------------------------------------------
    # Page Builders
    # ------------------------------------------------------------------
    def _build_dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("<h2>Mini Photo Shop</h2>")
        desc = QLabel(
            "Cross-Platform Computer Vision Learning and Image Processing System.\n"
            "Select a module on the left or use quick actions below."
        )
        desc.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(desc)

        quick_group = QGroupBox("Quick Actions")
        ql = QVBoxLayout(quick_group)
        open_btn = QPushButton("Open Image")
        open_btn.clicked.connect(self.open_image)
        hist_btn = QPushButton("Open Histogram Analysis")
        hist_btn.clicked.connect(self.open_histogram_analysis)
        export_btn = QPushButton("Go to Export & Save")
        export_btn.clicked.connect(lambda: self.nav_list.setCurrentRow(8))
        ql.addWidget(open_btn)
        ql.addWidget(hist_btn)
        ql.addWidget(export_btn)
        layout.addWidget(quick_group)

        info_group = QGroupBox("Current Session Info")
        il = QVBoxLayout(info_group)
        self.dash_info_label = QLabel("No image loaded.")
        self.dash_info_label.setWordWrap(True)
        il.addWidget(self.dash_info_label)
        layout.addWidget(info_group)

        recent_group = QGroupBox("Recently Opened Images")
        rl = QVBoxLayout(recent_group)
        self.recent_list = QListWidget()
        rl.addWidget(self.recent_list)
        layout.addWidget(recent_group)
        layout.addStretch()
        return page

    def _build_upload_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        open_btn = QPushButton("Upload Image (PNG, JPG, JPEG, BMP)")
        open_btn.clicked.connect(self.open_image)
        gray_btn = QPushButton("Convert Current Image to Grayscale")
        gray_btn.clicked.connect(self.convert_grayscale)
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
        form.addRow("Parameter / Angle / Level:", self.editor_param)
        form.addRow("Resize Width:", self.editor_width)
        form.addRow("Resize Height:", self.editor_height)
        layout.addLayout(form)

        apply_btn = QPushButton("Apply Photo Editor Operation")
        apply_btn.clicked.connect(self.apply_editor_operation)
        layout.addWidget(apply_btn)
        layout.addStretch()
        return page

    def _build_enhancement_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.enhance_op = QComboBox()
        self.enhance_op.addItems(
            [
                "Image Negative",
                "Log Transformation",
                "Gamma Transformation",
                "Histogram Equalization",
            ]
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
            [
                "Mean Filter",
                "Gaussian Filter",
                "Median Filter",
                "Salt-and-Pepper Noise",
                "Sharpen Image",
            ]
        )
        self.kernel_spin = QSpinBox()
        self.kernel_spin.setRange(3, 15)
        self.kernel_spin.setSingleStep(2)
        self.kernel_spin.setValue(3)

        self.border_combo = QComboBox()
        self.border_combo.addItems(["replicate", "zero"])

        form.addRow("Filter / Effect:", self.filter_op)
        form.addRow("Kernel Size:", self.kernel_spin)
        form.addRow("Padding Mode:", self.border_combo)
        layout.addLayout(form)

        apply_btn = QPushButton("Apply Filter / Effect")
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

        apply_btn = QPushButton("Run Computer Vision Tool")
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
        layout.addWidget(QLabel("Processing History:"))
        layout.addWidget(self.history_list)
        layout.addWidget(restore_btn)
        return page

    def _build_export_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.jpeg_quality_spin = QSpinBox()
        self.jpeg_quality_spin.setRange(1, 100)
        self.jpeg_quality_spin.setValue(95)
        form.addRow("JPEG Quality (1-100):", self.jpeg_quality_spin)
        layout.addLayout(form)

        save_btn = QPushButton("Save / Export Image")
        save_btn.clicked.connect(self.save_image)
        report_btn = QPushButton("Export Processing Report (.md)")
        report_btn.clicked.connect(self.export_report)
        self.export_info_label = QLabel("No export performed yet.")
        self.export_info_label.setWordWrap(True)

        layout.addWidget(save_btn)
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
        form.addRow("Butterworth Order (n):", self.freq_order)
        layout.addLayout(form)

        apply_btn = QPushButton("Apply Frequency Domain Operation")
        apply_btn.clicked.connect(self.apply_frequency_tool)
        layout.addWidget(apply_btn)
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

        apply_btn = QPushButton("Run Restoration / Noise Tool")
        apply_btn.clicked.connect(self.apply_restoration_tool)
        self.rest_metrics_label = QLabel("Quality metrics & estimates appear here.")
        self.rest_metrics_label.setWordWrap(True)
        layout.addWidget(apply_btn)
        layout.addWidget(self.rest_metrics_label)
        layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Helpers & Actions
    # ------------------------------------------------------------------
    def _require_image(self):
        img = self.history.current_image
        if img is None:
            QMessageBox.warning(self, "No Image", "Please open an image first.")
            return None
        return img

    def _commit_result(self, operation, result, parameters=None):
        self.history.push(operation, result, parameters)
        self._update_previews()
        self._refresh_dashboard()
        self.status_label.setText(f"Applied: {operation}")

    def _numpy_to_pixmap(self, img):
        if img.ndim == 2:
            h, w = img.shape
            qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg).scaled(
            360, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

    def _update_previews(self):
        orig = self.history.original_image
        curr = self.history.current_image
        if orig is not None:
            self.original_label.setPixmap(self._numpy_to_pixmap(orig))
        if curr is not None:
            self.processed_label.setPixmap(self._numpy_to_pixmap(curr))
            stats = histogram.intensity_statistics(curr)
            self.hist_stats_label.setText(
                f"Min: {stats['min']} | Max: {stats['max']} | Mean: {stats['mean']:.2f}"
            )

    def _refresh_dashboard(self):
        curr = self.history.current_image
        if curr is None:
            self.dash_info_label.setText("No image loaded.")
            return
        props = image_properties.get_image_properties(curr, self.current_path)
        self.dash_info_label.setText(
            f"Dimensions: {props['dimensions']}\n"
            f"Color Mode: {props['color_mode']}\n"
            f"Operations Applied: {self.history.operation_count}\n"
            f"Last Operation: {self.history.last_operation}"
        )

    def _refresh_history_list(self):
        self.history_list.clear()
        for item in self.history.get_history_summary():
            marker = " <-- current" if item["active"] else ""
            self.history_list.addItem(
                f"Step {item['step']}: {item['operation']}{marker}"
            )

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not path:
            return
        try:
            img = image_io.load_image(path)
            img = image_io.resize_if_too_large(img, max_dimension=1920)
            self.current_path = path
            self.history.set_original(img)
            if path not in self.recent_files:
                self.recent_files.insert(0, path)
                self.recent_list.clear()
                self.recent_list.addItems(self.recent_files[:10])
            props = image_properties.get_image_properties(img, path)
            self.upload_props_label.setText(
                f"Dimensions: {props['dimensions']}\n"
                f"Color Mode: {props['color_mode']}\n"
                f"Bits per Pixel: {props['bits_per_pixel']}\n"
                f"Gray Levels (L): {props['gray_levels']}\n"
                f"File Size: {props['file_size_kb']} KB"
            )
            self._update_previews()
            self._refresh_dashboard()
            self.status_label.setText(f"Loaded: {os.path.basename(path)}")
        except Exception as err:
            QMessageBox.critical(self, "Load Error", str(err))

    def convert_grayscale(self):
        img = self._require_image()
        if img is None:
            return
        self._commit_result("Convert to Grayscale", image_io.convert_to_grayscale(img))

    def undo_action(self):
        if self.history.can_undo():
            self.history.undo()
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()

    def redo_action(self):
        if self.history.can_redo():
            self.history.redo()
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()

    def reset_image(self):
        if self.history.original_image is not None:
            self.history.reset_to_original()
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()

    def restore_selected_history(self):
        row = self.history_list.currentRow()
        if row >= 0:
            self.history.restore_step(row)
            self._update_previews()
            self._refresh_dashboard()
            self._refresh_history_list()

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
                space = op.replace("Color Space: ", "")
                res = color_ops.convert_color_space(img, space)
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

    def open_histogram_analysis(self):
        img = self._require_image()
        if img is None:
            return
        HistogramWindow(img, self).exec()

    def export_histogram_png(self):
        img = self._require_image()
        if img is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Histogram Plot", "histogram.png", "PNG (*.png)"
        )
        if not path:
            return
        fig = histogram_visualization.plot_histogram(img)
        fig.savefig(path)
        QMessageBox.information(self, "Saved", f"Histogram saved to {path}")

    def apply_cv_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.cv_op.currentText()
        p = self.cv_param.value()
        try:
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
                QMessageBox.information(
                    self, "Object Count", f"Detected objects: {count}"
                )
            else:
                return
            self._commit_result(op, res)
        except Exception as err:
            QMessageBox.critical(self, "CV Tool Error", str(err))

    def save_image(self):
        img = self._require_image()
        if img is None:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "processed.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)",
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            if "JPEG" in selected_filter:
                path += ".jpg"
            elif "BMP" in selected_filter:
                path += ".bmp"
            else:
                path += ".png"
        try:
            info = export_image(
                path,
                img,
                jpeg_quality=self.jpeg_quality_spin.value(),
                original_file_path=self.current_path,
            )
            self.last_export_info = info
            self.export_info_label.setText(
                f"Format: {info['format']}\n"
                f"Original Size: {info['original_size_bytes']} bytes\n"
                f"Exported Size: {info['exported_size_bytes']} bytes\n"
                f"Difference: {info['size_difference_bytes']} bytes"
            )
            QMessageBox.information(self, "Saved", "Image exported successfully.")
        except Exception as err:
            QMessageBox.critical(self, "Export Error", str(err))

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
            path,
            props,
            self.history.get_history_summary(),
            export_info=self.last_export_info,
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
            if op == "Magnitude Spectrum":
                res = frequency_domain.magnitude_spectrum(img)
            elif op == "Phase Spectrum":
                res = frequency_domain.phase_spectrum(img)
            elif op == "Ideal Low-Pass Filter (ILPF)":
                mask = frequency_domain.ideal_lowpass_filter(img.shape, d0)
                res = frequency_domain.apply_frequency_filter(img, mask)
            elif op == "Ideal High-Pass Filter (IHPF)":
                mask = frequency_domain.ideal_highpass_filter(img.shape, d0)
                res = frequency_domain.apply_frequency_filter(img, mask)
            elif op == "Butterworth High-Pass Filter (BHPF)":
                mask = frequency_domain.butterworth_highpass_filter(img.shape, d0, n)
                res = frequency_domain.apply_frequency_filter(img, mask)
            elif op == "Gaussian High-Pass Filter (GHPF)":
                mask = frequency_domain.gaussian_highpass_filter(img.shape, d0)
                res = frequency_domain.apply_frequency_filter(img, mask)
            else:
                return
            self._commit_result(op, res, {"D0": d0, "order": n})
        except Exception as err:
            QMessageBox.critical(self, "Frequency Domain Error", str(err))

    def apply_restoration_tool(self):
        img = self._require_image()
        if img is None:
            return
        op = self.rest_op.currentText()
        k = self.rest_kernel.value()
        try:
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
                    f"Gaussian Mean: {g['mean']:.2f} | Var: {g['variance']:.2f} | "
                    f"Robust σ: {g['robust_sigma']:.2f}\n"
                    f"Rayleigh σ (MoM): {r['sigma_mom']:.2f} | (MLE): {r['sigma_mle']:.2f}"
                )
                return
            elif op == "Compute MSE & SNR vs Original":
                orig = self.history.original_image
                mse = quality_metrics.calculate_mse(orig, img)
                snr = quality_metrics.calculate_snr(orig, img)
                self.rest_metrics_label.setText(
                    f"MSE: {mse:.4f} | SNR: {snr:.2f} dB"
                )
                return
            else:
                return
            self._commit_result(op, res, {"filter_size": k})
        except Exception as err:
            QMessageBox.critical(self, "Restoration Error", str(err))


if __name__ == "__main__":
    application = QApplication(sys.argv)
    window = MiniPhotoShop()
    window.show()
    sys.exit(application.exec())
