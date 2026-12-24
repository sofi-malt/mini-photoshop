
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QTabWidget, QWidget,
    QLabel, QTableWidget, QTableWidgetItem
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from app.core.histogram_visualization import (
    plot_histogram,
    plot_normalized_histogram,
    plot_cdf
)
from app.core.histogram import equalization_table


class HistogramWindow(QDialog):

    def __init__(self, image, parent=None):
        super().__init__(parent)

        self.image = image
        self.setWindowTitle("Histogram Analysis")
        self.resize(1000, 700)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()

        self.add_plot_tab(tabs, "Frequency", plot_histogram(image))
        self.add_plot_tab(
            tabs, "Normalized", plot_normalized_histogram(image)
        )
        self.add_plot_tab(tabs, "CDF", plot_cdf(image))

        table_tab = QWidget()
        table_layout = QVBoxLayout(table_tab)

        table = equalization_table(image)
        widget = QTableWidget(256, 5)

        widget.setHorizontalHeaderLabels([
            "Intensity", "Frequency", "Probability",
            "CDF", "Mapped Intensity"
        ])

        for row in range(256):
            values = [
                table["intensity"][row],
                table["frequency"][row],
                table["probability"][row],
                table["cdf"][row],
                table["mapped_intensity"][row]
            ]

            for col, value in enumerate(values):
                widget.setItem(
                    row, col, QTableWidgetItem(str(value))
                )

        table_layout.addWidget(widget)
        tabs.addTab(table_tab, "Equalization Table")
        layout.addWidget(tabs)

    def add_plot_tab(self, tabs, name, figure):
        page = QWidget()
        layout = QVBoxLayout(page)
        canvas = FigureCanvasQTAgg(figure)
        layout.addWidget(canvas)
        tabs.addTab(page, name)
