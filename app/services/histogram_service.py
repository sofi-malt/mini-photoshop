
import os
import csv

from app.core import histogram
from app.core import histogram_visualization


def analyze_image(image):
    if image is None:
        raise ValueError("No image provided.")

    if image.ndim != 2:
        raise ValueError("Convert image to grayscale before analysis.")

    return histogram_visualization.get_histogram_report(image)


def save_histogram(image, output_path):
    if not output_path.lower().endswith(".png"):
        raise ValueError("Histogram charts must use PNG format.")

    fig = histogram_visualization.plot_histogram(
        image,
        "Image Histogram",
        output_path
    )

    import matplotlib.pyplot as plt
    plt.close(fig)

    return output_path


def export_equalization_table(image, output_path):
    table = histogram.equalization_table(image)

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Intensity",
            "Frequency",
            "Probability",
            "CDF",
            "Mapped Intensity"
        ])

        for i in range(256):
            writer.writerow([
                int(table["intensity"][i]),
                int(table["frequency"][i]),
                float(table["probability"][i]),
                float(table["cdf"][i]),
                int(table["mapped_intensity"][i])
            ])

    return output_path

