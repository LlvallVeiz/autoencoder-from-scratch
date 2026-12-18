"""Preview figure from a real training run (original/noisy/recon + loss)."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import corrupt
from .model import Autoencoder

def preview_figure(path: str, model: Autoencoder, X_test: np.ndarray,
                   history: list[float], metrics: dict, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    idx = np.linspace(0, len(X_test) - 1, 6).astype(int)
    originals = X_test[idx]
    noisy = corrupt(originals, rng)
    recon = model.reconstruct(noisy)
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(3, 7, width_ratios=[1]*6 + [2.6],
                          hspace=0.5, wspace=0.35)
    for row, (label, imgs) in enumerate(
            [("original", originals), ("noisy input", noisy),
             ("reconstruction", recon)]):
        for col in range(6):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(imgs[col].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=10)
    ax = fig.add_subplot(gs[:, 6])
    ax.plot(range(1, len(history) + 1), history, lw=1.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train MSE")
    ax.set_title("Training loss", fontsize=11)
    ax.grid(alpha=0.3)
    fig.suptitle(
        "Denoising autoencoder 64-32-16-32-64 (NumPy, manual backprop)\n"
        f"held-out MSE {metrics['test_mse']:.4f} | PSNR {metrics['test_psnr_db']:.1f} dB | "
        f"denoising {metrics['noisy_mse']:.4f} -> {metrics['denoised_mse']:.4f}",
        fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
