"""Vanilla / denoising autoencoder with manual backpropagation.

Architecture: 64 -> 32 (tanh) -> latent (tanh) -> 32 (tanh) -> 64 (sigmoid).
Only NumPy is used for the core; no PyTorch/TensorFlow/scikit-learn model.
"""
from __future__ import annotations
import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

class Autoencoder:
    def __init__(self, input_dim: int = 64, hidden_dim: int = 32,
                 latent_dim: int = 16, seed: int = 0):
        if min(input_dim, hidden_dim, latent_dim) < 1:
            raise ValueError("dimensions must be positive")
        if latent_dim >= input_dim:
            raise ValueError("latent_dim must be a bottleneck (< input_dim)")
        self.dims = [input_dim, hidden_dim, latent_dim, hidden_dim, input_dim]
        self.latent_dim = latent_dim
        rng = np.random.default_rng(seed)
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for fan_in, fan_out in zip(self.dims[:-1], self.dims[1:]):
            scale = np.sqrt(2.0 / (fan_in + fan_out))  # Xavier/Glorot scale
            self.W.append(rng.normal(0, scale, (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

    @property
    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.params))

    def _forward(self, X: np.ndarray) -> list[np.ndarray]:
        acts = [X]
        h = X
        for i in range(4):
            z = h @ self.W[i] + self.b[i]
            h = _sigmoid(z) if i == 3 else np.tanh(z)
            acts.append(h)
        return acts

    def encode(self, X: np.ndarray) -> np.ndarray:
        h = np.tanh(X @ self.W[0] + self.b[0])
        return np.tanh(h @ self.W[1] + self.b[1])

    def decode(self, Z: np.ndarray) -> np.ndarray:
        h = np.tanh(Z @ self.W[2] + self.b[2])
        return _sigmoid(h @ self.W[3] + self.b[3])

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(X))

    def loss_and_grads(self, X_in: np.ndarray,
                       X_target: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """MSE loss and exact manual gradients for all weights/biases."""
        acts = self._forward(X_in)
        out = acts[-1]
        err = out - X_target
        loss = float(np.mean(err**2))
        delta = 2.0 * err / err.size * out * (1 - out)  # sigmoid output
        grad_W: list[np.ndarray] = [None] * 4  # type: ignore[list-item]
        grad_b: list[np.ndarray] = [None] * 4  # type: ignore[list-item]
        for i in reversed(range(4)):
            grad_W[i] = acts[i].T @ delta
            grad_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1 - acts[i]**2)  # tanh
        return loss, grad_W + grad_b

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Per-sample MSE; used as the anomaly score."""
        return np.mean((self.reconstruct(X) - X)**2, axis=1)
