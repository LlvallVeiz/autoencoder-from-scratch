# Research notes

## Idea

An autoencoder learns to copy its input through a narrow bottleneck, so the
latent code must capture the structure of the data rather than memorise
pixels. A *denoising* autoencoder (Vincent et al.) is trained to reconstruct
the clean input from a corrupted one, which forces robust features and gives
two free applications demonstrated here: denoising and anomaly detection via
reconstruction error (off-manifold inputs reconstruct poorly).

## This implementation

- 64 -> 32 (tanh) -> 16 (tanh, latent) -> 32 (tanh) -> 64 (sigmoid),
  5,264 parameters, MSE loss, manual backpropagation (gradient-checked in
  tests), Adam optimiser written from scratch, full-batch training.
- Data: procedurally generated 8x8 shapes (bars, diagonal, cross, ring, X,
  block, checkerboard) with seeded jitter — no dataset download and no
  scikit-learn dependency. 1,600 train / 400 held-out test images.
- Corruption: gaussian noise (sigma 0.25) + 15% random masking, resampled
  every epoch; target is always the clean image.
- Vanilla mode (`--mode vanilla`) trains input = target for comparison.

## References

- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality
  of data with neural networks. *Science*, 313(5786), 504–507.
  https://doi.org/10.1126/science.1127647
- Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008).
  Extracting and composing robust features with denoising autoencoders.
  *ICML 2008*, 1096–1103. https://doi.org/10.1145/1390156.1390294
- Vincent, P., Larochelle, H., Lajoie, I., Bengio, Y., & Manzagol, P.-A.
  (2010). Stacked denoising autoencoders: learning useful representations
  in a deep network with a local denoising criterion. *JMLR*, 11,
  3371–3408. https://www.jmlr.org/papers/v11/vincent10a.html
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*,
  Chapter 14: Autoencoders. MIT Press.
  https://www.deeplearningbook.org/contents/autoencoders.html
- Kingma, D. P., & Ba, J. (2015). Adam: a method for stochastic
  optimization. *ICLR 2015*. https://arxiv.org/abs/1412.6980
