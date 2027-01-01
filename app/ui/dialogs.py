from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from app.core.drawing import ASPECT_RATIOS, compute_aspect_crop_rect


class NewImageDialog(QDialog):
    """Dialog to create a new blank canvas with dimensions, color, and mode."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Image")
        self.setMinimumWidth(320)
        self._custom_color = QColor(255, 255, 255)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.width_spin = QSpinBox()
        self.width_spin.setRange(16, 4096)
        self.width_spin.setValue(800)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(16, 4096)
        self.height_spin.setValue(600)

        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["White", "Black", "Transparent (RGBA)", "Custom Color..."])
        self.bg_combo.currentTextChanged.connect(self._on_bg_changed)

        self.color_btn = QPushButton("Choose Color")
        self.color_btn.clicked.connect(self._pick_color)
        self.color_btn.setEnabled(False)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["RGB Color (3-ch)", "Grayscale (1-ch)"])

        form.addRow("Width (px):", self.width_spin)
        form.addRow("Height (px):", self.height_spin)
        form.addRow("Background:", self.bg_combo)
        form.addRow("", self.color_btn)
        form.addRow("Color Mode:", self.mode_combo)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_bg_changed(self, text):
        is_custom = text == "Custom Color..."
        self.color_btn.setEnabled(is_custom)
        if text == "Transparent (RGBA)":
            self.mode_combo.setEnabled(False)
        else:
            self.mode_combo.setEnabled(True)

    def _pick_color(self):
        c = QColorDialog.getColor(self._custom_color, self, "Select Background Color")
        if c.isValid():
            self._custom_color = c
            self.color_btn.setText(c.name())

    def get_values(self):
        w = self.width_spin.value()
        h = self.height_spin.value()
        bg = self.bg_combo.currentText()
        if bg == "Transparent (RGBA)":
            return w, h, (0, 0, 0, 0), 4
        if bg == "Black":
            bgr = (0, 0, 0)
        elif bg == "Custom Color...":
            bgr = (self._custom_color.blue(), self._custom_color.green(), self._custom_color.red())
        else:
            bgr = (255, 255, 255)
        channels = 1 if self.mode_combo.currentIndex() == 1 else 3
        return w, h, bgr, channels


class CustomCropDialog(QDialog):
    """Dialog for exact custom crop coordinates and aspect ratios."""

    def __init__(self, img_w, img_h, parent=None, initial_rect=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Crop")
        self.img_w = img_w
        self.img_h = img_h

        x0, y0, w0, h0 = initial_rect or (0, 0, img_w, img_h)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.ratio_combo = QComboBox()
        self.ratio_combo.addItems(list(ASPECT_RATIOS.keys()))
        self.ratio_combo.currentTextChanged.connect(self._apply_ratio)

        self.x_spin = QSpinBox()
        self.x_spin.setRange(0, max(0, img_w - 1))
        self.x_spin.setValue(int(x0))

        self.y_spin = QSpinBox()
        self.y_spin.setRange(0, max(0, img_h - 1))
        self.y_spin.setValue(int(y0))

        self.w_spin = QSpinBox()
        self.w_spin.setRange(1, img_w)
        self.w_spin.setValue(max(1, int(w0)))

        self.h_spin = QSpinBox()
        self.h_spin.setRange(1, img_h)
        self.h_spin.setValue(max(1, int(h0)))

        center_btn = QPushButton("Center Selection")
        center_btn.clicked.connect(self._center)

        form.addRow("Aspect Ratio:", self.ratio_combo)
        form.addRow("X:", self.x_spin)
        form.addRow("Y:", self.y_spin)
        form.addRow("Width:", self.w_spin)
        form.addRow("Height:", self.h_spin)
        layout.addLayout(form)
        layout.addWidget(center_btn)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_ratio(self, name):
        ratio = ASPECT_RATIOS.get(name)
        if ratio is None:
            return
        x, y, w, h = compute_aspect_crop_rect(
            self.img_w, self.img_h,
            self.x_spin.value(), self.y_spin.value(),
            self.w_spin.value(), self.h_spin.value(),
            aspect_ratio=ratio,
        )
        self.x_spin.setValue(x)
        self.y_spin.setValue(y)
        self.w_spin.setValue(w)
        self.h_spin.setValue(h)

    def _center(self):
        w, h = self.w_spin.value(), self.h_spin.value()
        self.x_spin.setValue(max(0, (self.img_w - w) // 2))
        self.y_spin.setValue(max(0, (self.img_h - h) // 2))

    def get_rect(self):
        ratio = ASPECT_RATIOS.get(self.ratio_combo.currentText())
        return compute_aspect_crop_rect(
            self.img_w, self.img_h,
            self.x_spin.value(), self.y_spin.value(),
            self.w_spin.value(), self.h_spin.value(),
            aspect_ratio=ratio,
        )


class StraightenDialog(QDialog):
    """Fine angle straightening dialog (-45 to +45 degrees)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Straighten Image")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(-450, 450)
        self.slider.setValue(0)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(-45.0, 45.0)
        self.spin.setSingleStep(0.5)
        self.spin.setDecimals(1)
        self.spin.setSuffix("°")

        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / 10.0))
        self.spin.valueChanged.connect(lambda v: self.slider.setValue(int(round(v * 10))))

        row.addWidget(QLabel("Angle:"))
        row.addWidget(self.slider, stretch=1)
        row.addWidget(self.spin)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_angle(self):
        return float(self.spin.value())


class PreferencesDialog(QDialog):
    """Dialog for user preferences (theme, grid, autosave, confirmations, JPEG quality)."""

    def __init__(self, prefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(360)
        self._prefs = dict(prefs)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        self.theme_combo.setCurrentText(prefs.get("theme", "dark"))

        self.grid_spin = QSpinBox()
        self.grid_spin.setRange(8, 256)
        self.grid_spin.setValue(int(prefs.get("grid_size", 32)))

        self.jpeg_spin = QSpinBox()
        self.jpeg_spin.setRange(1, 100)
        self.jpeg_spin.setValue(int(prefs.get("default_jpeg_quality", 95)))

        self.autosave_chk = QCheckBox("Enable background autosave (.mps)")
        self.autosave_chk.setChecked(bool(prefs.get("autosave_enabled", True)))

        self.autosave_sec = QSpinBox()
        self.autosave_sec.setRange(15, 600)
        self.autosave_sec.setSuffix(" s")
        self.autosave_sec.setValue(int(prefs.get("autosave_interval_sec", 60)))

        self.confirm_chk = QCheckBox("Confirm before destructive actions (Reset / Close)")
        self.confirm_chk.setChecked(bool(prefs.get("confirm_destructive", True)))

        form.addRow("Theme:", self.theme_combo)
        form.addRow("Grid Spacing (px):", self.grid_spin)
        form.addRow("Default JPEG Quality:", self.jpeg_spin)
        form.addRow("", self.autosave_chk)
        form.addRow("Autosave Interval:", self.autosave_sec)
        form.addRow("", self.confirm_chk)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_preferences(self):
        self._prefs["theme"] = self.theme_combo.currentText()
        self._prefs["grid_size"] = self.grid_spin.value()
        self._prefs["default_jpeg_quality"] = self.jpeg_spin.value()
        self._prefs["autosave_enabled"] = self.autosave_chk.isChecked()
        self._prefs["autosave_interval_sec"] = self.autosave_sec.value()
        self._prefs["confirm_destructive"] = self.confirm_chk.isChecked()
        return self._prefs
