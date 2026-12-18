import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autoencoder.model import Autoencoder
from autoencoder.adam import Adam
from autoencoder.data import make_dataset

class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = Autoencoder(latent_dim=16, seed=0)
        self.X, _ = make_dataset(32, seed=1)
    def test_architecture_dims(self):
        self.assertEqual(self.model.dims, [64, 32, 16, 32, 64])
    def test_encode_shape(self):
        self.assertEqual(self.model.encode(self.X).shape, (32, 16))
    def test_reconstruct_shape_range(self):
        r = self.model.reconstruct(self.X)
        self.assertEqual(r.shape, (32, 64))
        self.assertTrue(((r >= 0) & (r <= 1)).all())
    def test_param_count(self):
        # 64*32+32 + 32*16+16 + 16*32+32 + 32*64+64
        self.assertEqual(self.model.n_params, 5264)
    def test_latent_must_be_bottleneck(self):
        with self.assertRaises(ValueError):
            Autoencoder(latent_dim=64)
    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        X = self.X[:8]
        _, grads = self.model.loss_and_grads(X, X)
        eps = 1e-5
        for param, grad, idx in [(self.model.W[0], grads[0], (3, 5)),
                                 (self.model.W[1], grads[1], (2, 1)),
                                 (self.model.W[3], grads[3], (7, 9)),
                                 (self.model.b[2], grads[6], (4,))]:
            orig = param[idx]
            param[idx] = orig + eps
            plus, _ = self.model.loss_and_grads(X, X)
            param[idx] = orig - eps
            minus, _ = self.model.loss_and_grads(X, X)
            param[idx] = orig
            numeric = (plus - minus) / (2 * eps)
            self.assertAlmostEqual(numeric, grad[idx], places=6)
    def test_adam_step_reduces_quadratic(self):
        p = [np.array([3.0])]
        opt = Adam(p, lr=0.1)
        for _ in range(50):
            opt.step(p, [2 * p[0]])
        self.assertLess(abs(p[0][0]), 0.5)
    def test_reconstruction_error_shape(self):
        self.assertEqual(self.model.reconstruction_error(self.X).shape, (32,))

if __name__ == "__main__":
    unittest.main()
