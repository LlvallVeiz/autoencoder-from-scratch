import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autoencoder.data import (make_dataset, corrupt, add_gaussian_noise,
                              add_masking_noise, random_anomalies,
                              shuffled_anomalies, CLASS_NAMES)

class TestData(unittest.TestCase):
    def test_shapes_and_range(self):
        X, y = make_dataset(80, seed=1)
        self.assertEqual(X.shape, (80, 64))
        self.assertTrue(((X >= 0) & (X <= 1)).all())
        self.assertEqual(set(y.tolist()), set(range(8)))
    def test_deterministic(self):
        a, _ = make_dataset(40, seed=3)
        b, _ = make_dataset(40, seed=3)
        self.assertTrue(np.array_equal(a, b))
    def test_exclude_class(self):
        _, y = make_dataset(70, seed=1, exclude_classes=(7,))
        self.assertNotIn(7, y.tolist())
    def test_class_names(self):
        self.assertEqual(len(CLASS_NAMES), 8)
    def test_corruption_changes_input(self):
        X, _ = make_dataset(40, seed=1)
        noisy = corrupt(X, np.random.default_rng(0))
        self.assertGreater(np.mean((noisy - X)**2), 0.005)
        self.assertTrue(((noisy >= 0) & (noisy <= 1)).all())
    def test_masking_all(self):
        X, _ = make_dataset(10, seed=1)
        self.assertTrue((add_masking_noise(X, 1.0, np.random.default_rng(0)) == 0).all())
    def test_gaussian_zero_sigma(self):
        X, _ = make_dataset(10, seed=1)
        self.assertTrue(np.allclose(add_gaussian_noise(X, 0.0, np.random.default_rng(0)), X))
    def test_anomalies(self):
        X, _ = make_dataset(20, seed=1)
        self.assertEqual(random_anomalies(20, 0).shape, (20, 64))
        sh = shuffled_anomalies(X, 0)
        self.assertTrue(np.allclose(np.sort(sh, axis=1), np.sort(X, axis=1)))

if __name__ == "__main__":
    unittest.main()
