import math
import numpy as np


def add_gaussian_noise(image, mean=0.0, sigma=20.0, seed=None):
    """Additive Gaussian noise: I'(x,y) = I(x,y) + n(x,y), n ~ N(mean, sigma^2)."""
    if image is None:
        raise ValueError("No image provided.")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_uniform_noise(image, low=-20.0, high=20.0, seed=None):
    """Additive Uniform noise: I'(x,y) = I(x,y) + n(x,y), n ~ U(low, high)."""
    if image is None:
        raise ValueError("No image provided.")
    if low > high:
        raise ValueError("low must be <= high.")
    rng = np.random.default_rng(seed)
    noise = rng.uniform(low, high, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_speckle_noise(image, sigma=0.1, seed=None):
    """Multiplicative speckle noise: I'(x,y) = I(x,y) * (1 + n(x,y))."""
    if image is None:
        raise ValueError("No image provided.")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=image.shape)
    result = image.astype(np.float32) * (1.0 + noise)
    return np.clip(result, 0, 255).astype(np.uint8)


def add_salt_and_pepper_noise(image, p=0.02, q=0.02, seed=None):
    """Impulse salt-and-pepper noise: P(255)=p, P(0)=q."""
    if image is None:
        raise ValueError("No image provided.")
    if not (0.0 <= p <= 1.0 and 0.0 <= q <= 1.0) or (p + q > 1.0):
        raise ValueError("Probabilities p and q must be in [0, 1] with p + q <= 1.")
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    probs = rng.random(image.shape[:2])
    if noisy.ndim == 3 and noisy.shape[2] == 4:
        noisy[probs < p, :3] = 255
        noisy[(probs >= p) & (probs < p + q), :3] = 0
    else:
        noisy[probs < p] = 255
        noisy[(probs >= p) & (probs < p + q)] = 0
    return noisy


def add_random_valued_impulse_noise(image, prob=0.05, seed=None):
    """Random-valued impulse noise: corrupted pixels replaced with U[0, 255]."""
    if image is None:
        raise ValueError("No image provided.")
    if not 0.0 <= prob <= 1.0:
        raise ValueError("prob must be between 0.0 and 1.0.")
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    mask = rng.random(image.shape[:2]) < prob
    if noisy.ndim == 3 and noisy.shape[2] == 4:
        random_vals = rng.integers(0, 256, size=(*image.shape[:2], 3), dtype=np.uint8)
        noisy[mask, :3] = random_vals[mask]
    else:
        random_vals = rng.integers(0, 256, size=image.shape, dtype=np.uint8)
        noisy[mask] = random_vals[mask]
    return noisy


def estimate_gaussian_parameters(image):
    """Estimate mean, variance, and robust MAD-based sigma."""
    if image is None:
        raise ValueError("No image provided.")
    arr = image.astype(np.float64)
    mean_val = float(np.mean(arr))
    var_val = float(np.var(arr))
    median_val = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median_val)))
    robust_sigma = 1.4826 * mad
    return {
        "mean": mean_val,
        "variance": var_val,
        "std_dev": math.sqrt(var_val),
        "mad": mad,
        "robust_sigma": robust_sigma,
    }


def estimate_rayleigh_scale(image):
    """Estimate Rayleigh scale parameter sigma via Method of Moments and MLE."""
    if image is None:
        raise ValueError("No image provided.")
    arr = image.astype(np.float64)
    mu_hat = float(np.mean(arr))
    sigma_mom = mu_hat / math.sqrt(math.pi / 2.0)
    sigma_mle = math.sqrt(float(np.mean(arr ** 2)) / 2.0)
    return {"sigma_mom": sigma_mom, "sigma_mle": sigma_mle}


def gaussian_pdf(z, mean=0.0, sigma=1.0):
    z = np.asarray(z, dtype=np.float64)
    return (1.0 / (math.sqrt(2.0 * math.pi) * sigma)) * np.exp(
        -((z - mean) ** 2) / (2.0 * sigma ** 2)
    )


def rayleigh_pdf(z, a=0.0, b=1.0):
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    mask = z >= a
    out[mask] = (2.0 / b) * (z[mask] - a) * np.exp(-((z[mask] - a) ** 2) / b)
    return out


def erlang_pdf(z, a=1.0, b=2):
    z = np.asarray(z, dtype=np.float64)
    b = int(b)
    out = np.zeros_like(z)
    mask = z >= 0
    out[mask] = (
        (a ** b) * (z[mask] ** (b - 1)) / math.factorial(b - 1)
    ) * np.exp(-a * z[mask])
    return out


def exponential_pdf(z, a=1.0):
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    mask = z >= 0
    out[mask] = a * np.exp(-a * z[mask])
    return out


def uniform_pdf(z, a=0.0, b=1.0):
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    mask = (z >= a) & (z <= b)
    out[mask] = 1.0 / (b - a)
    return out
