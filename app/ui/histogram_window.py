from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from app.core.histogram import equalization_table
from app.core.histogram_visualization import (
    compare_histograms,
    plot_cdf,
    plot_histogram,
    plot_normalized_histogram,
)


class HistogramWindow(QDialog):
    """Histogram Analysis dialog with frequency, normalized, CDF, comparison, table, and PNG export."""

    def __init__(self, image, parent=None, processed_image=None):
        super().__init__(parent)

        self.image = image
        self.processed_image = processed_image
        self.figures = []
        self.setWindowTitle("Histogram Analysis")
        self.resize(1000, 720)

        layout = QVBoxLayout(self)

        stats_label = QLabel(
            f"<b>Intensity Stats:</b> Min = {int(image.min())} | "
            f"Max = {int(image.max())} | Mean = {float(image.mean()):.2f}"
        )
        layout.addWidget(stats_label)

        self.tabs = QTabWidget()
        self.add_plot_tab(self.tabs, "Frequency", plot_histogram(image))
        self.add_plot_tab(
            self.tabs, "Normalized", plot_normalized_histogram(image)
        )
        self.add_plot_tab(self.tabs, "CDF", plot_cdf(image))

        if processed_image is not None:
            self.add_plot_tab(
                self.tabs,
                "Original vs Processed",
                compare_histograms(image, processed_image),
            )

        table_tab = QWidget()
        table_layout = QVBoxLayout(table_tab)

        table = equalization_table(image)
        widget = QTableWidget(256, 5)
        widget.setHorizontalHeaderLabels(
            [
                "Intensity",
                "Frequency",
                "Probability",
                "CDF",
                "Mapped Intensity",
            ]
        )

        for row in range(256):
            values = [
                table["intensity"][row],
                table["frequency"][row],
                table["probability"][row],
                table["cdf"][row],
                table["mapped_intensity"][row],
            ]
            for col, value in enumerate(values):
                widget.setItem(row, col, QTableWidgetItem(str(value)))

        table_layout.addWidget(widget)
        self.tabs.addTab(table_tab, "Equalization Table")
        layout.addWidget(self.tabs)

        export_btn = QPushButton("Export Current Plot as PNG")
        export_btn.clicked.connect(self.export_current_plot)
        layout.addWidget(export_btn)

    def add_plot_tab(self, tabs, name, figure):
        page = QWidget()
        layout = QVBoxLayout(page)
        canvas = FigureCanvasQTAgg(figure)
        layout.addWidget(canvas)
        tabs.addTab(page, name)
        self.figures.append((tabs.count() - 1, figure))

    def export_current_plot(self):
        current_idx = self.tabs.currentIndex()
        selected_fig = None
        for idx, fig in self.figures:
            if idx == current_idx:
                selected_fig = fig
                break
        if selected_fig is None:
            QMessageBox.information(
                self,
                "Select a Plot Tab",
                "Switch to a plot tab (Frequency, Normalized, CDF, or Comparison) to export.",
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Histogram Plot", "histogram_plot.png", "PNG (*.png)"
        )
        if not path:
            return
        selected_fig.savefig(path)
        QMessageBox.information(self, "Exported", f"Plot saved to {path}")

    def closeEvent(self, event):
        for _, fig in self.figures:
            plt.close(fig)
        self.figures.clear()
        super().closeEvent(event)
