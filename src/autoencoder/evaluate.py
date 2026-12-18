"""Held-out evaluation: reconstruction, denoising, anomaly, interpolation."""
from __future__ import annotations
import math
import numpy as np
from .data import corrupt, random_anomalies, shuffled_anomalies
from .model import Autoencoder

def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b)**2))

def psnr_from_mse(value: float, peak: float = 1.0) -> float:
    if value <= 0:
        return float("inf")
    return 10.0 * math.log10(peak**2 / value)

def evaluate(model: Autoencoder, X_test: np.ndarray, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    recon = model.reconstruct(X_test)
    clean_mse = mse(recon, X_test)
    noisy = corrupt(X_test, rng)
    noisy_mse = mse(noisy, X_test)
    denoised_mse = mse(model.reconstruct(noisy), X_test)
    normal_scores = model.reconstruction_error(X_test)
    random_scores = model.reconstruction_error(
        random_anomalies(len(X_test), seed + 1))
    shuffled_scores = model.reconstruction_error(
        shuffled_anomalies(X_test, seed + 2))
    return {
        "test_mse": clean_mse,
        "test_psnr_db": psnr_from_mse(clean_mse),
        "noisy_mse": noisy_mse,
        "denoised_mse": denoised_mse,
        "denoising_improvement_pct": 100.0 * (1 - denoised_mse / noisy_mse),
        "anomaly_normal_mse": float(normal_scores.mean()),
        "anomaly_random_mse": float(random_scores.mean()),
        "anomaly_shuffled_mse": float(shuffled_scores.mean()),
        "anomaly_ratio_random": float(random_scores.mean() / normal_scores.mean()),
    }

def interpolate_latent(model: Autoencoder, x_a: np.ndarray, x_b: np.ndarray,
                       steps: int = 5) -> np.ndarray:
    """Decode linear interpolations between two latent codes."""
    if steps < 2:
        raise ValueError("steps must be at least 2")
    z_a = model.encode(x_a.reshape(1, -1))[0]
    z_b = model.encode(x_b.reshape(1, -1))[0]
    alphas = np.linspace(0, 1, steps).reshape(-1, 1)
    return model.decode((1 - alphas) * z_a + alphas * z_b)
