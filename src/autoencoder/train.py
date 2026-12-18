"""Training loop: full-batch Adam, vanilla or denoising objective."""
from __future__ import annotations
import numpy as np
from .adam import Adam
from .data import corrupt
from .model import Autoencoder

def train(model: Autoencoder, X: np.ndarray, epochs: int = 300,
          lr: float = 0.01, mode: str = "denoising", seed: int = 0,
          sigma: float = 0.25, mask_fraction: float = 0.15,
          log_every: int = 50) -> list[float]:
    """Train in place; return per-epoch training MSE history.

    mode='denoising': input is corrupted each epoch, target is clean X
    (Vincent et al.). mode='vanilla': input equals target.
    """
    if mode not in ("denoising", "vanilla"):
        raise ValueError("mode must be 'denoising' or 'vanilla'")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    history: list[float] = []
    for epoch in range(1, epochs + 1):
        X_in = corrupt(X, rng, sigma, mask_fraction) if mode == "denoising" else X
        loss, grads = model.loss_and_grads(X_in, X)
        opt.step(model.params, grads)
        history.append(loss)
        if log_every and (epoch % log_every == 0 or epoch == 1):
            print(f"epoch {epoch:4d}  train MSE {loss:.6f}")
    return history
