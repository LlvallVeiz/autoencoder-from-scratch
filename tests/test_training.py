import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autoencoder.model import Autoencoder
from autoencoder.data import make_dataset
from autoencoder.train import train
from autoencoder.evaluate import evaluate, interpolate_latent, psnr_from_mse

class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, _ = make_dataset(800, seed=1)
        cls.X_test, _ = make_dataset(200, seed=2)
        cls.model = Autoencoder(latent_dim=16, seed=0)
        cls.history = train(cls.model, cls.X_train, epochs=300, lr=0.01,
                            mode="denoising", seed=0, log_every=0)
        cls.metrics = evaluate(cls.model, cls.X_test)
    def test_loss_decreases(self):
        self.assertLess(self.history[-1], self.history[0] * 0.5)
    def test_history_length(self):
        self.assertEqual(len(self.history), 300)
    def test_heldout_reconstruction_reasonable(self):
        self.assertLess(self.metrics["test_mse"], 0.03)
        self.assertGreater(self.metrics["test_psnr_db"], 15.0)
    def test_denoising_improves(self):
        self.assertLess(self.metrics["denoised_mse"], self.metrics["noisy_mse"])
    def test_anomaly_scores_higher(self):
        self.assertGreater(self.metrics["anomaly_random_mse"],
                           self.metrics["anomaly_normal_mse"] * 3)
        self.assertGreater(self.metrics["anomaly_shuffled_mse"],
                           self.metrics["anomaly_normal_mse"])
    def test_interpolation_endpoints(self):
        interp = interpolate_latent(self.model, self.X_test[0],
                                    self.X_test[1], steps=5)
        self.assertEqual(interp.shape, (5, 64))
        recon_a = self.model.reconstruct(self.X_test[0].reshape(1, -1))[0]
        self.assertTrue(np.allclose(interp[0], recon_a, atol=1e-9))
    def test_psnr(self):
        self.assertAlmostEqual(psnr_from_mse(0.01), 20.0, places=6)
        self.assertEqual(psnr_from_mse(0.0), float("inf"))
    def test_vanilla_mode_trains(self):
        model = Autoencoder(latent_dim=8, seed=1)
        X, _ = make_dataset(200, seed=1)
        hist = train(model, X, epochs=30, mode="vanilla", log_every=0)
        self.assertLess(hist[-1], hist[0])
    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            train(Autoencoder(), self.X_train, epochs=1, mode="nope")

if __name__ == "__main__":
    unittest.main()
