from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import numpy as np

from app.core import frequency_domain as fd


class FrequencyDomainWindow(QDialog):
    """14-tab Chapter 4 Frequency Domain Learning & Laboratory Window."""

    def __init__(self, image=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.setWindowTitle("Chapter 4: Frequency Domain Processing Lab")
        self.resize(1100, 750)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()

        tabs.addTab(
            self._info_tab(
                "<h3>1. Introduction to Frequency Domain</h3>"
                "<p><b>Fourier Series:</b> Periodic functions expressed as sums of sines and cosines.</p>"
                "<p><b>Fourier Transform:</b> Non-periodic functions expressed as integrals of sines and cosines.</p>"
                "<p><b>Low Frequencies:</b> Smooth, gradual intensity changes and broad structures.</p>"
                "<p><b>High Frequencies:</b> Rapid intensity changes, edges, fine details, and textures.</p>"
            ),
            "1. Intro",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>2. Fourier Series & Transform</h3>"
                "<p><b>1D Continuous FT:</b> <code>F(u) = ∫ f(x) e^(-j2πux) dx</code></p>"
                "<p><b>2D Continuous FT:</b> <code>F(u,v) = ∬ f(x,y) e^(-j2π(ux+vy)) dx dy</code></p>"
                "<p><b>1D DFT:</b> <code>F(u) = (1/M) Σ f(x)[cos(2πux/M) - j sin(2πux/M)]</code></p>"
            ),
            "2. Fourier",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>3. Frequency Spectrum</h3>"
                "<p><b>Magnitude Spectrum:</b> Strength of each frequency component.</p>"
                "<p><b>Phase Spectrum:</b> Spatial arrangement of frequency components.</p>"
            ),
            "3. Spectrum",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>4. Basic Mathematical Concepts</h3>"
                "<p><b>Euler's Formula:</b> <code>e^(ix) = cos(x) + i sin(x)</code></p>"
                "<p>When x = 0: <code>e^0 = cos(0) + i sin(0) = 1</code></p>"
                "<p>When x = π: <code>e^(iπ) = cos(π) + i sin(π) = -1</code> (Euler's identity)</p>"
            ),
            "4. Math",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>5. Impulses & Sifting Property</h3>"
                "<p><b>Unit Impulse at Origin:</b> <code>F(μ) = ∫ δ(t) e^(-j2πμt) dt = 1</code></p>"
                "<p>The DFT of δ[n] being a constant indicates that the impulse function contains all frequencies equally.</p>"
            ),
            "5. Impulses",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>6. DFT & IDFT Laboratory (Lecture 3×3 Example)</h3>"
                "<p>For f = [[1,2,3],[4,5,6],[7,0,1]], DC component F(0,0) = 29.</p>"
                "<pre>dft = np.fft.fft2(image)\nidft = np.fft.ifft2(dft).real</pre>"
            ),
            "6. DFT/IDFT",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>7. Ideal Low-Pass Filter (ILPF)</h3>"
                "<p><code>H(u,v) = 1 if D(u,v) &lt;= D0 else 0</code></p>"
                "<p><code>D(u,v) = sqrt((u - u0)^2 + (v - v0)^2)</code></p>"
                "<p>Removes high-frequency noise and smooths the image.</p>"
            ),
            "7. ILPF",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>8. Ideal High-Pass Filter (IHPF)</h3>"
                "<p><code>H_HP(u,v) = 1 - H_LP(u,v)</code></p>"
                "<p>Enhances edges and fine details, but can introduce ringing.</p>"
            ),
            "8. IHPF",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>9. Butterworth High-Pass Filter (BHPF)</h3>"
                "<p><code>H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))</code></p>"
                "<p>Order n controls transition sharpness between attenuated and passed frequencies.</p>"
            ),
            "9. BHPF",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>10. Gaussian High-Pass Filter (GHPF)</h3>"
                "<p><code>H(u,v) = 1 - exp(-D(u,v)^2 / (2 * D0^2))</code></p>"
                "<p>Provides smooth edge detection and sharpening without ringing.</p>"
            ),
            "10. GHPF",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>11. High-Pass Filter Comparison</h3>"
                "<p><b>IHPF:</b> Sharp cutoff, strong ringing.</p>"
                "<p><b>BHPF:</b> Smooth transition controlled by order n.</p>"
                "<p><b>GHPF:</b> Smoothest transition, no ringing.</p>"
            ),
            "11. Compare",
        )
        tabs.addTab(self._build_hp_thresh_tab(), "12. HPF+Thresh")
        tabs.addTab(
            self._info_tab(
                "<h3>13. Application Areas of Frequency Domain Filtering</h3>"
                "<ul>"
                "<li>Image Enhancement</li><li>Noise Removal</li><li>Image Restoration</li>"
                "<li>Edge Detection</li><li>Texture Analysis</li><li>Medical Imaging</li>"
                "<li>Remote Sensing</li><li>Biometric Recognition</li>"
                "</ul>"
            ),
            "13. Applications",
        )
        tabs.addTab(
            self._info_tab(
                "<h3>14. Exercises & Knowledge Check</h3>"
                "<p>1. What does a constant DFT of δ[n] mean? (All frequencies present equally.)</p>"
                "<p>2. Which frequencies represent edges? (High frequencies.)</p>"
                "<p>3. Which filter avoids ringing artifacts? (GHPF.)</p>"
            ),
            "14. Exercises",
        )

        layout.addWidget(tabs)

    def _info_tab(self, html):
        w = QWidget()
        l = QVBoxLayout(w)
        te = QTextEdit()
        te.setReadOnly(True)
        te.setHtml(html)
        l.addWidget(te)
        return w

    def _build_hp_thresh_tab(self):
        w = QWidget()
        l = QVBoxLayout(w)
        l.addWidget(
            QLabel(
                "<b>Lecture Example (Slide 51):</b> BHPF (order=4, D0=50) + Binary Thresholding"
            )
        )
        row = QHBoxLayout()
        self.thresh_spin = QSpinBox()
        self.thresh_spin.setRange(0, 255)
        self.thresh_spin.setValue(127)
        run_btn = QPushButton("Run BHPF (n=4, D0=50) + Threshold")
        run_btn.clicked.connect(self._run_hp_thresh)
        row.addWidget(QLabel("Threshold:"))
        row.addWidget(self.thresh_spin)
        row.addWidget(run_btn)
        l.addLayout(row)

        self.hp_status = QLabel("Click Run to test on the current image.")
        l.addWidget(self.hp_status)
        l.addStretch()
        return w

    def _run_hp_thresh(self):
        if self.image is None:
            self.hp_status.setText("No image loaded in main window.")
            return
        hp, th = fd.highpass_with_threshold(
            self.image, cutoff=50, order=4, threshold=self.thresh_spin.value()
        )
        white_pixels = int(np.sum(th == 255))
        self.hp_status.setText(
            f"Completed BHPF (order=4, D0=50) + Threshold={self.thresh_spin.value()}. "
            f"Foreground pixels: {white_pixels}"
        )
