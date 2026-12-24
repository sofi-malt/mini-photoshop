from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


CURRICULUM_TOPICS = {
    "Ch 1-3: Gray-Level Transformations (Negative, Log, Gamma)": (
        "<h3>Gray-Level Transformations</h3>"
        "<p><b>Negative:</b> <code>s = L - 1 - r</code> (for 8-bit, L = 256: s = 255 - r)</p>"
        "<p><b>Log Transform:</b> <code>s = c * log(1 + r)</code> — expands dark pixels.</p>"
        "<p><b>Gamma (Power-Law):</b> <code>s = c * r^γ</code> — γ &lt; 1 brightens, γ &gt; 1 darkens.</p>"
    ),
    "Ch 4: 2D DFT & IDFT": (
        "<h3>2D Discrete Fourier Transform (DFT & IDFT)</h3>"
        "<p><b>Euler's Formula:</b> <code>e^(jθ) = cos(θ) + j sin(θ)</code></p>"
        "<p><b>2D DFT:</b> <code>F(u,v) = Σ_x Σ_y f(x,y) e^(-j2π(ux/M + vy/N))</code></p>"
        "<p><b>2D IDFT:</b> <code>f(x,y) = (1/MN) Σ_u Σ_v F(u,v) e^(j2π(ux/M + vy/N))</code></p>"
        "<p><b>Lecture 3×3 Example:</b> For f = [[1,2,3],[4,5,6],[7,0,1]], DC component F(0,0) = 29.</p>"
        "<pre>dft = np.fft.fftshift(np.fft.fft2(image))\n"
        "idft = np.fft.ifft2(np.fft.ifftshift(dft)).real</pre>"
    ),
    "Ch 4: Frequency-Domain Filters (ILPF, IHPF, BHPF, GHPF)": (
        "<h3>Frequency-Domain Filtering</h3>"
        "<p><b>Euclidean Distance:</b> <code>D(u,v) = sqrt((u - u0)^2 + (v - v0)^2)</code></p>"
        "<p><b>ILPF:</b> H(u,v) = 1 if D(u,v) &lt;= D0 else 0 (smooths, removes high frequencies)</p>"
        "<p><b>IHPF:</b> H(u,v) = 1 - ILPF(u,v)</p>"
        "<p><b>BHPF:</b> H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n)) (smooth transition, less ringing)</p>"
        "<p><b>GHPF:</b> H(u,v) = 1 - exp(-D(u,v)^2 / (2 * D0^2))</p>"
    ),
    "Ch 5: Noise Models & Parameter Estimation": (
        "<h3>Image Noise Models</h3>"
        "<p><b>Additive:</b> <code>I'(x,y) = I(x,y) + n(x,y)</code> (Gaussian, Uniform)</p>"
        "<p><b>Multiplicative:</b> <code>I'(x,y) = I(x,y) * n(x,y)</code> (Speckle)</p>"
        "<p><b>Impulse:</b> Salt-and-pepper P(255)=p, P(0)=q; Random-valued impulse.</p>"
        "<p><b>Robust Gaussian σ:</b> <code>σ_hat ≈ 1.4826 × MAD</code></p>"
    ),
    "Ch 5: Spatial Restoration Mean Filters": (
        "<h3>Restoration in the Presence of Noise Only</h3>"
        "<p><b>Arithmetic Mean:</b> Simple neighborhood average.</p>"
        "<p><b>Geometric Mean:</b> <code>(Π I(k,l))^(1/mn)</code> — comparable smoothing, retains more detail.</p>"
        "<p><b>Harmonic Mean:</b> Works well for salt noise, fails for pepper noise.</p>"
        "<p><b>Contraharmonic Mean:</b> <code>Σ I^(Q+1) / Σ I^Q</code> — Q &gt; 0 removes pepper, Q &lt; 0 removes salt.</p>"
    ),
    "Ch 5: Image Quality Metrics (MSE & SNR)": (
        "<h3>Image Quality Metrics</h3>"
        "<p><b>MSE:</b> <code>MSE = (1 / mn) Σ Σ (I(i,j) - I_hat(i,j))^2</code></p>"
        "<p><b>SNR (dB):</b> <code>SNR = 10 * log10(Σ I^2 / Σ (I - I_hat)^2)</code></p>"
        "<p>Lower MSE and higher SNR indicate better restoration quality.</p>"
    ),
}


class LearningCenterWidget(QWidget):
    """Educational Learning Center organized by course chapter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        header.addWidget(QLabel("<b>Select Topic:</b>"))
        self.topic_combo = QComboBox()
        self.topic_combo.addItems(list(CURRICULUM_TOPICS.keys()))
        self.topic_combo.currentTextChanged.connect(self._update_content)
        header.addWidget(self.topic_combo, stretch=1)
        layout.addLayout(header)

        self.viewer = QTextEdit()
        self.viewer.setReadOnly(True)
        layout.addWidget(self.viewer)

        self._update_content(self.topic_combo.currentText())

    def _update_content(self, topic):
        self.viewer.setHtml(CURRICULUM_TOPICS.get(topic, ""))
