
import os
import numpy as np
import matplotlib.pyplot as plt

from app.core.histogram import (
    calculate_histogram,
    normalized_histogram,
    cumulative_distribution,
    equalization_table,
    histogram_statistics
)


def plot_histogram(image, title="Image Histogram", save_path=None):
    if image is None:
        raise ValueError("No image provided.")

    if image.ndim == 2:
        hist = calculate_histogram(image)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(np.arange(len(hist)), hist)
        ax.set_title(title)
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)

    elif image.ndim == 3 and image.shape[2] in (3, 4):
        fig, ax = plt.subplots(figsize=(9, 5))

        for channel, name in enumerate(["Blue", "Green", "Red"]):
            hist = calculate_histogram(image[:, :, channel])
            ax.plot(np.arange(256), hist, label=name)

        ax.set_title(title)
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

    else:
        raise ValueError("Unsupported image format.")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_normalized_histogram(image, save_path=None):
    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    values = normalized_histogram(image)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(256), values)
    ax.set_title("Normalized Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_cdf(image, save_path=None):
    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    values = cumulative_distribution(image)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(256), values)
    ax.set_title("Cumulative Distribution Function")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Cumulative Probability")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def compare_histograms(original, processed, save_path=None):
    if original.ndim != 2 or processed.ndim != 2:
        raise ValueError("Both images must be grayscale.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(original.ravel(), bins=256, range=(0, 256))
    axes[0].set_title("Original Histogram")
    axes[0].set_xlabel("Intensity")
    axes[0].set_ylabel("Frequency")

    axes[1].hist(processed.ravel(), bins=256, range=(0, 256))
    axes[1].set_title("Processed Histogram")
    axes[1].set_xlabel("Intensity")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def get_histogram_report(image):
    if image.ndim != 2:
        raise ValueError("Use a grayscale image.")

    stats = histogram_statistics(image)
    hist = calculate_histogram(image)
    table = equalization_table(image)

    return {
        "statistics": stats,
        "histogram": hist,
        "normalized": normalized_histogram(image),
        "cdf": cumulative_distribution(image),
        "equalization_table": table
    }

