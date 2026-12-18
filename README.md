# Autoencoder From Scratch

![Original, noisy and reconstructed 8x8 shapes with the training loss curve](assets/preview.png)

A **denoising + vanilla autoencoder implemented from first principles in
NumPy** — manual backpropagation, a hand-written Adam optimiser, no
PyTorch/TensorFlow/scikit-learn model. The network compresses 8x8 shape
images through a 16-number bottleneck (`64 -> 32 -> 16 -> 32 -> 64`,
5,264 parameters) and learns to reconstruct clean images from corrupted
ones. On 400 held-out images it reaches **MSE 0.0144 (PSNR 18.41 dB)**,
cuts corruption error from **0.0528 to 0.0172 (67.3% better)**, and flags
random-noise anomalies with **12.9x** the reconstruction error of normal
shapes.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

**Skills:** Python, NumPy, neural networks from scratch, backpropagation,
Adam optimisation, representation learning, denoising, anomaly detection,
latent-space interpolation, gradient checking, unit testing (25 tests),
Matplotlib visualisation.

## Background

Autoencoders (Hinton & Salakhutdinov, 2006) learn compact codes by copying
inputs through a bottleneck. Denoising autoencoders (Vincent et al., 2008)
reconstruct clean data from corrupted inputs, learning robust features.
Because off-manifold inputs reconstruct poorly, reconstruction error doubles
as an anomaly score — all three ideas are implemented and measured here.

## Data

Procedurally generated 8x8 shapes (horizontal/vertical bars, diagonal,
cross, ring, X, block, checkerboard) with seeded position/intensity jitter
and pixel noise — no dataset download, fully reproducible. 1,600 training
and 400 held-out test images (different seeds), flattened to 64 values in
[0, 1]. Corruption for denoising training: gaussian noise (sigma 0.25) plus
15% random masking, resampled every epoch.

## Quick start

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 -m autoencoder train            # denoising, 300 epochs
PYTHONPATH=src python3 -m autoencoder eval             # held-out metrics (JSON)
PYTHONPATH=src python3 -m autoencoder demo             # + interpolation + preview
PYTHONPATH=src python3 -m autoencoder train --mode vanilla --latent 8
python3 examples/demo.py                               # full demo + assets/preview.png
```

## Example output (real run)

```text
epoch    1  train MSE 0.214219
epoch  100  train MSE 0.041184
epoch  300  train MSE 0.016800
params=5264 latent=16 first_mse=0.214219 final_mse=0.016800
held-out MSE=0.014427 PSNR=18.41 dB
denoising: noisy MSE=0.052764 -> denoised MSE=0.017246 (67.3% better)
anomaly MSE: normal=0.014427 random=0.186358 (12.9x) shuffled=0.124589
latent interpolation: 5 steps, mean |delta| per step=0.1046
```

Full saved output: `examples/output/demo.txt`. The preview figure above is
generated from this same seeded run.

## Project structure

```text
src/autoencoder/  data, model (manual backprop), adam, train, evaluate,
                  visualize, cli
examples/         demo.py + saved real output
tests/            25 unittest tests incl. numerical gradient check,
                  denoising gain, anomaly separation, interpolation
docs/             RESEARCH.md, DESIGN.md
assets/           preview.png from the real run above
```

## Design decisions

- tanh hidden layers + sigmoid output for [0, 1] pixels; gradients verified
  against finite differences in tests.
- Full-batch Adam (lr 0.01, 300 epochs): deterministic and auditable.
- Synthetic seeded data keeps the repo dependency-light (NumPy core,
  Matplotlib only for the figure) and every number reproducible.

## Limitations

Toy synthetic domain, MSE reconstructions are blurry, no convolutions, no
variational/contractive regularisation. Metrics describe this task only —
the point is a correct, inspectable implementation of the core algorithm.

## Tests

```bash
python3 -m unittest discover -s tests -v   # 25 tests
```

## References

See [docs/RESEARCH.md](docs/RESEARCH.md) — Hinton & Salakhutdinov (2006),
Vincent et al. (2008, 2010), Goodfellow et al. *Deep Learning* ch. 14,
Kingma & Ba (2015).

## License

MIT — see [LICENSE](LICENSE).
