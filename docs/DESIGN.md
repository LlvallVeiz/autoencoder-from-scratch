# Design

## Layout

- `src/autoencoder/data.py` — seeded synthetic 8x8 shapes, corruption
  (gaussian + masking), anomaly generators (random / pixel-shuffled).
- `model.py` — encoder/decoder, manual backprop, reconstruction error.
- `adam.py` — Adam from scratch with bias correction.
- `train.py` — full-batch training, `denoising` or `vanilla` objective.
- `evaluate.py` — held-out MSE/PSNR, denoising gain, anomaly scores,
  latent interpolation.
- `visualize.py` — original/noisy/reconstruction grid + loss curve.
- `cli.py` — `train`, `eval`, `demo` subcommands.

## Decisions

- **Synthetic shapes instead of a downloaded dataset**: zero downloads,
  fully seeded, and the structure (bars/rings/checkerboards) is exactly what
  a 16-dim bottleneck can and cannot capture. Held-out images use a
  different seed, so metrics measure generalisation, not memorisation.
- **tanh hidden + sigmoid output** matches inputs in [0, 1] and keeps
  gradients well-behaved for a hand-written implementation; correctness is
  proven by a numerical gradient check in `tests/test_model.py`.
- **Full-batch Adam** (lr 0.01, 300 epochs) is deterministic and simple;
  mini-batching would add shuffling state without changing the lesson.
- **Anomaly = reconstruction error**, reported for uniform-random and
  pixel-shuffled inputs against normal held-out shapes.

## Limitations

Tiny synthetic domain, MSE loss (blurry reconstructions), no convolutional
structure, no variational/contractive regularisation. Numbers describe this
toy task only.
