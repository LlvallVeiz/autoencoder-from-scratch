"""Denoising/vanilla autoencoder from scratch in NumPy."""
from .model import Autoencoder
from .data import make_dataset, corrupt
from .train import train
from .evaluate import evaluate, interpolate_latent

__version__ = "0.1.0"
__all__ = ["Autoencoder", "make_dataset", "corrupt", "train",
           "evaluate", "interpolate_latent", "__version__"]
