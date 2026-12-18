"""Deterministic synthetic 8x8 shape dataset.

scikit-learn is not required: shapes (bars, cross, ring, X, block,
checkerboard, diagonals) are generated procedurally with seeded jitter in
position/intensity and small pixel noise, then flattened to 64 values in
[0, 1]. This keeps the repo dependency-light and fully reproducible.
"""
from __future__ import annotations
import numpy as np

CLASS_NAMES = ["h-bar", "v-bar", "diag", "cross",
               "ring", "x", "block", "checker"]

def make_shape(cls: int, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((8, 8))
    a = int(rng.integers(1, 7)); b = int(rng.integers(1, 7))
    if cls == 0:
        img[a, :] = 1
    elif cls == 1:
        img[:, a] = 1
    elif cls == 2:
        np.fill_diagonal(img, 1)
    elif cls == 3:
        img[a, :] = 1; img[:, b] = 1
    elif cls == 4:
        img[1:7, 1] = 1; img[1:7, 6] = 1; img[1, 1:7] = 1; img[6, 1:7] = 1
    elif cls == 5:
        for k in range(8):
            img[k, k] = 1; img[k, 7-k] = 1
    elif cls == 6:
        img[a:a+2, b:b+2] = 1
    elif cls == 7:
        img[::2, ::2] = 1; img[1::2, 1::2] = 1
    else:
        raise ValueError(f"unknown class {cls}")
    img = img * rng.uniform(0.75, 1.0)
    img = img + rng.normal(0, 0.05, (8, 8))
    return np.clip(img, 0, 1)

def make_dataset(n: int, seed: int,
                 exclude_classes: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Return (X shape (n,64) in [0,1], y class labels), seeded/shuffled."""
    if n < 1:
        raise ValueError("n must be positive")
    classes = [c for c in range(8) if c not in exclude_classes]
    if not classes:
        raise ValueError("cannot exclude every class")
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 64)); y = np.zeros(n, dtype=int)
    for i in range(n):
        cls = classes[i % len(classes)]
        y[i] = cls
        X[i] = make_shape(cls, rng).ravel()
    idx = rng.permutation(n)
    return X[idx], y[idx]

def add_gaussian_noise(X: np.ndarray, sigma: float,
                       rng: np.random.Generator) -> np.ndarray:
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    return np.clip(X + rng.normal(0, sigma, X.shape), 0, 1)

def add_masking_noise(X: np.ndarray, fraction: float,
                      rng: np.random.Generator) -> np.ndarray:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    keep = rng.random(X.shape) >= fraction
    return X * keep

def corrupt(X: np.ndarray, rng: np.random.Generator,
            sigma: float = 0.25, mask_fraction: float = 0.15) -> np.ndarray:
    """Denoising-autoencoder corruption: gaussian noise + random masking."""
    return add_masking_noise(add_gaussian_noise(X, sigma, rng),
                             mask_fraction, rng)

def random_anomalies(n: int, seed: int) -> np.ndarray:
    """Uniform-random images: clearly off the shape manifold."""
    return np.random.default_rng(seed).random((n, 64))

def shuffled_anomalies(X: np.ndarray, seed: int) -> np.ndarray:
    """Same pixel histogram, destroyed spatial structure."""
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(row) for row in X])
