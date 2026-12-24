import math
import numpy as np


def calculate_mse(original, processed):
    """Calculate Mean Squared Error (MSE) between original and processed images."""
    if original is None or processed is None:
        raise ValueError("Both original and processed images are required.")
    if original.shape != processed.shape:
        raise ValueError("Images must have the same shape.")
    diff = original.astype(np.float64) - processed.astype(np.float64)
    return float(np.mean(diff ** 2))


def calculate_snr(original, processed):
    """Calculate Signal-to-Noise Ratio (SNR) in decibels (dB)."""
    mse = calculate_mse(original, processed)
    if mse == 0.0:
        return float("inf")
    signal_power = float(np.mean(original.astype(np.float64) ** 2))
    if signal_power == 0.0:
        return 0.0
    return 10.0 * math.log10(signal_power / mse)
