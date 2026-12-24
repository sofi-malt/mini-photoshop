
import sys
import os
import cv2
import numpy as np

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout,
    QGridLayout, QFileDialog, QComboBox, QMessageBox,
    QSpinBox, QDoubleSpinBox, QGroupBox
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt

from app.core import transformations
from app.core import spatial_filters
from app.core import histogram
from app.core import image_io
from app.core import image_properties
from app.core import geometric


class MiniPhotoShop(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Mini Photo Shop")
        self.resize(1350, 950)

        self.original = None
        self.current = None
        self.current_path = None

        self.build_interface()

    def build_interface(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)

        title = QLabel("MINI PHOTO SHOP")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size:28px;font-weight:bold;padding:12px;"
        )
        layout.addWidget(title)

        self.info = QLabel("Welcome! Open an image to begin.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet(
            "background:white;padding:10px;border:1px solid #ccc;"
        )
        layout.addWidget(self.info)

        previews = QHBoxLayout()

        self.original_view = QLabel("Original Image")
        self.result_view = QLabel("Processed Image")

        for view in [self.original_view, self.result_view]:
            view.setMinimumSize(400, 300)
            view.setAlignment(Qt.AlignCenter)
            view.setStyleSheet(
                "background:#252525;color:white;"
                "border:1px solid gray;"
            )

        previews.addWidget(self.original_view)
        previews.addWidget(self.result_view)
        layout.addLayout(previews)

        # Existing image processing controls
        controls = QGroupBox("Image Enhancement and Filters")
        control_layout = QGridLayout(controls)

        self.operation = QComboBox()
        self.operation.addItems([
            "Negative",
            "Log Transformation",
            "Gamma Transformation",
            "Mean Filter",
            "Gaussian Filter",
            "Median Filter",
            "Histogram Equalization",
            "Convert to Grayscale",
            "Brightness",
            "Contrast",
            "Sharpen"
        ])

        self.kernel = QSpinBox()
        self.kernel.setRange(3, 15)
        self.kernel.setSingleStep(2)
        self.kernel.setValue(3)

        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.1, 5.0)
        self.gamma.setValue(1.5)

        self.padding = QComboBox()
        self.padding.addItems(["replicate", "zero"])

        apply_button = QPushButton("Apply Processing")
        apply_button.clicked.connect(self.apply_operation)

        control_layout.addWidget(QLabel("Operation"), 0, 0)
        control_layout.addWidget(self.operation, 0, 1)
        control_layout.addWidget(QLabel("Kernel"), 0, 2)
        control_layout.addWidget(self.kernel, 0, 3)
        control_layout.addWidget(QLabel("Gamma"), 0, 4)
        control_layout.addWidget(self.gamma, 0, 5)
        control_layout.addWidget(QLabel("Padding"), 0, 6)
        control_layout.addWidget(self.padding, 0, 7)
        control_layout.addWidget(apply_button, 0, 8)

        layout.addWidget(controls)

        # Photo Editor controls
        editor = QGroupBox("Photo Editor")
        editor_layout = QGridLayout(editor)

        self.editor_operation = QComboBox()
        self.editor_operation.addItems([
            "Resize",
            "Spatial Sampling",
            "Quantization",
            "Rotate",
            "Flip",
            "Crop"
        ])

        self.resize_width = QSpinBox()
        self.resize_width.setRange(1, 10000)
        self.resize_width.setValue(500)

        self.resize_height = QSpinBox()
        self.resize_height.setRange(1, 10000)
        self.resize_height.setValue(500)

        self.interpolation = QComboBox()
        self.interpolation.addItems([
            "nearest", "bilinear", "bicubic"
        ])

        self.sampling_factor = QSpinBox()
        self.sampling_factor.setRange(2, 50)
        self.sampling_factor.setValue(2)

        self.quantization_levels = QSpinBox()
        self.quantization_levels.setRange(2, 256)
        self.quantization_levels.setValue(4)

        self.rotation_angle = QSpinBox()
        self.rotation_angle.setRange(-360, 360)
        self.rotation_angle.setValue(90)

        self.flip_direction = QComboBox()
        self.flip_direction.addItems([
            "horizontal", "vertical", "both"
        ])

        self.crop_x = QSpinBox()
        self.crop_y = QSpinBox()
        self.crop_width = QSpinBox()
        self.crop_height = QSpinBox()

        for spin in [
            self.crop_x, self.crop_y,
            self.crop_width, self.crop_height
        ]:
            spin.setRange(0, 10000)

        self.crop_width.setValue(100)
        self.crop_height.setValue(100)

        editor_layout.addWidget(
            QLabel("Editor Operation"), 0, 0
        )
        editor_layout.addWidget(
            self.editor_operation, 0, 1
        )

        editor_layout.addWidget(QLabel("Width"), 0, 2)
        editor_layout.addWidget(self.resize_width, 0, 3)
        editor_layout.addWidget(QLabel("Height"), 0, 4)
        editor_layout.addWidget(self.resize_height, 0, 5)

        editor_layout.addWidget(
            QLabel("Interpolation"), 0, 6
        )
        editor_layout.addWidget(
            self.interpolation, 0, 7
        )

        editor_layout.addWidget(
            QLabel("Sampling factor"), 1, 0
        )
        editor_layout.addWidget(
            self.sampling_factor, 1, 1
        )

        editor_layout.addWidget(
            QLabel("Quantization levels"), 1, 2
        )
        editor_layout.addWidget(
            self.quantization_levels, 1, 3
        )

        editor_layout.addWidget(
            QLabel("Rotation angle"), 1, 4
        )
        editor_layout.addWidget(
            self.rotation_angle, 1, 5
        )

        editor_layout.addWidget(
            QLabel("Flip direction"), 1, 6
        )
        editor_layout.addWidget(
            self.flip_direction, 1, 7
        )

        editor_layout.addWidget(QLabel("Crop X"), 2, 0)
        editor_layout.addWidget(self.crop_x, 2, 1)
        editor_layout.addWidget(QLabel("Crop Y"), 2, 2)
        editor_layout.addWidget(self.crop_y, 2, 3)
        editor_layout.addWidget(QLabel("Crop Width"), 2, 4)
        editor_layout.addWidget(self.crop_width, 2, 5)
        editor_layout.addWidget(QLabel("Crop Height"), 2, 6)
        editor_layout.addWidget(self.crop_height, 2, 7)

        editor_button = QPushButton("Apply Photo Editor")
        editor_button.clicked.connect(self.apply_editor_operation)
        editor_layout.addWidget(editor_button, 3, 0, 1, 8)

        layout.addWidget(editor)

        # Main buttons
        buttons = QHBoxLayout()

        open_button = QPushButton("Open Image")
        open_button.clicked.connect(self.open_image)

        reset_button = QPushButton("Reset")
        reset_button.clicked.connect(self.reset_image)

        save_button = QPushButton("Save Image")
        save_button.clicked.connect(self.save_image)

        buttons.addWidget(open_button)
        buttons.addWidget(reset_button)
        buttons.addWidget(save_button)

        layout.addLayout(buttons)

        self.setStyleSheet("""
            QMainWindow {
                background: #eeeeee;
            }
            QPushButton {
                padding: 9px;
                font-weight: bold;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                padding: 5px;
            }
        """)

    def show_image(self, image, view):
        if image is None:
            view.clear()
            return

        image = np.ascontiguousarray(image)

        if image.ndim == 2:
            height, width = image.shape
            qimage = QImage(
                image.data, width, height,
                image.strides[0],
                QImage.Format_Grayscale8
            ).copy()

        elif image.ndim == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width, channels = rgb.shape
            qimage = QImage(
                rgb.data, width, height,
                rgb.strides[0],
                QImage.Format_RGB888
            ).copy()

        else:
            raise ValueError("Unsupported image format.")

        pixmap = QPixmap.fromImage(qimage)

        view.setPixmap(
            pixmap.scaled(
                view.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def update_image_information(self):
        if self.current is None:
            return

        properties = image_properties.get_image_properties(
            self.current, self.current_path
        )

        file_name = (
            os.path.basename(self.current_path)
            if self.current_path else "Processed image"
        )

        self.info.setText(
            f"File: {file_name} | "
            f"Dimensions: {properties['dimensions']} | "
            f"Mode: {properties['color_mode']} | "
            f"Bits/pixel: {properties['bits_per_pixel']} | "
            f"Gray levels: {properties['gray_levels']} | "
            f"Size: {properties['file_size_kb']} KB"
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_image(self.original, self.original_view)
        self.show_image(self.current, self.result_view)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not path:
            return

        try:
            image = image_io.load_image(path)

            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2BGR
                )

            self.original = image.copy()
            self.current = image.copy()
            self.current_path = path

            height, width = image.shape[:2]

            self.resize_width.setValue(width)
            self.resize_height.setValue(height)
            self.crop_width.setValue(min(width, 100))
            self.crop_height.setValue(min(height, 100))

            self.crop_x.setMaximum(max(0, width - 1))
            self.crop_y.setMaximum(max(0, height - 1))
            self.crop_width.setMaximum(width)
            self.crop_height.setMaximum(height)

            self.show_image(self.original, self.original_view)
            self.show_image(self.current, self.result_view)
            self.update_image_information()

        except Exception as error:
            QMessageBox.critical(
                self, "Image Loading Error", str(error)
            )

    def apply_operation(self):
        if self.current is None:
            QMessageBox.warning(
                self, "No Image", "Open an image first."
            )
            return

        image = self.current.copy()
        operation = self.operation.currentText()

        try:
            if operation == "Negative":
                result = transformations.negative(image)

            elif operation == "Log Transformation":
                result = transformations.log_transform(image)

            elif operation == "Gamma Transformation":
                result = transformations.gamma_transform(
                    image, self.gamma.value()
                )

            elif operation == "Mean Filter":
                result = spatial_filters.mean_filter(
                    image, self.kernel.value(),
                    self.padding.currentText()
                )

            elif operation == "Gaussian Filter":
                result = spatial_filters.gaussian_filter(
                    image, self.kernel.value(),
                    self.padding.currentText()
                )

            elif operation == "Median Filter":
                result = spatial_filters.median_filter(
                    image, self.kernel.value(),
                    self.padding.currentText()
                )

            elif operation == "Histogram Equalization":
                result = histogram.equalize_histogram(image)

            elif operation == "Convert to Grayscale":
                result = image_io.convert_to_grayscale(image)

            elif operation == "Brightness":
                result = transformations.brightness(image, 30)

            elif operation == "Contrast":
                result = transformations.contrast(image, 1.3)

            elif operation == "Sharpen":
                kernel = [
                    [0, -1, 0],
                    [-1, 5, -1],
                    [0, -1, 0]
                ]
                result = spatial_filters.correlation(image, kernel)
                result = result.clip(0, 255).astype(np.uint8)

            else:
                return

            self.current = result
            self.show_image(self.current, self.result_view)
            self.update_image_information()

        except Exception as error:
            QMessageBox.critical(
                self, "Processing Error", str(error)
            )

    def apply_editor_operation(self):
        if self.current is None:
            QMessageBox.warning(
                self, "No Image", "Open an image first."
            )
            return

        image = self.current.copy()
        operation = self.editor_operation.currentText()

        try:
            if operation == "Resize":
                result = geometric.resize_image(
                    image,
                    self.resize_width.value(),
                    self.resize_height.value(),
                    self.interpolation.currentText()
                )

            elif operation == "Spatial Sampling":
                result = geometric.reduce_sampling(
                    image, self.sampling_factor.value()
                )

            elif operation == "Quantization":
                result = geometric.quantize_image(
                    image, self.quantization_levels.value()
                )

            elif operation == "Rotate":
                result = geometric.rotate_image(
                    image, self.rotation_angle.value()
                )

            elif operation == "Flip":
                result = geometric.flip_image(
                    image, self.flip_direction.currentText()
                )

            elif operation == "Crop":
                result = geometric.crop_image(
                    image,
                    self.crop_x.value(),
                    self.crop_y.value(),
                    self.crop_width.value(),
                    self.crop_height.value()
                )

            else:
                return

            self.current = result
            self.show_image(self.current, self.result_view)
            self.update_image_information()

        except Exception as error:
            QMessageBox.critical(
                self, "Photo Editor Error", str(error)
            )

    def reset_image(self):
        if self.original is None:
            return

        self.current = self.original.copy()
        self.show_image(self.current, self.result_view)
        self.update_image_information()

    def save_image(self):
        if self.current is None:
            QMessageBox.warning(
                self, "No Image", "Nothing to save."
            )
            return

        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Image", "processed.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)"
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
            image_io.save_image(path, self.current)
            QMessageBox.information(
                self, "Saved", "Image saved successfully."
            )

        except Exception as error:
            QMessageBox.critical(
                self, "Save Error", str(error)
            )


if __name__ == "__main__":
    application = QApplication(sys.argv)
    window = MiniPhotoShop()
    window.show()
    sys.exit(application.exec())
