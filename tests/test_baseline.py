"""Behavior checks for baseline metrics, editability, and output protection."""
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import tempfile
import unittest
from pathlib import Path
import numpy as np
from trashvision.data import ROOT
from trashvision.model import read_config, build_model, validate_config
from trashvision.training import metrics_from_predictions, train_baseline

class BaselineTests(unittest.TestCase):
    def test_macro_f1_counts_a_completely_missed_class(self):
        actual = [0, 0, 1, 1, 2, 2]
        probabilities = np.eye(3)[[0, 1, 1, 1, 1, 1]]
        result = metrics_from_predictions(actual, probabilities, ["a", "b", "c"])
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 4 / 7 + 0) / 3)
        self.assertEqual(result["per_class"]["c"]["recall"], 0)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [0, 2, 0]])

    def test_editable_architecture_returns_six_probabilities(self):
        config = read_config()
        config.update(conv_filters=[4, 8], dense_units=[12], kernel_size=3, pooling="global_average")
        model = build_model(config, 6)
        probabilities = model(np.zeros((2, 128, 128, 3), dtype=np.float32), training=False).numpy()
        self.assertEqual(probabilities.shape, (2, 6))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1], atol=1e-6)

    def test_invalid_sweep_values_fail_before_training(self):
        for key, value in (("epochs", 0), ("batch_size", -1), ("dropout", 1.0), ("learning_rate", float("nan"))):
            with self.subTest(key=key):
                config = read_config()
                config[key] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as directory:
            marker = Path(directory) / "keep.txt"
            marker.write_text("preserved")
            with self.assertRaises(FileExistsError):
                train_baseline(read_config(), directory)
            self.assertEqual(marker.read_text(), "preserved")

if __name__ == "__main__":
    unittest.main()
