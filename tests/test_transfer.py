"""Regression checks for preprocessing, export, fine-tuning, and loader resolution."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import tempfile
import unittest
import keras
import numpy as np
from trashvision.data import load_split
from trashvision.transfer import read_transfer_config, build_transfer_model, unfreeze_last_layers, compile_classifier

class TransferTests(unittest.TestCase):
    def test_both_preprocessing_contracts_and_serialized_exports(self):
        # Random weights exercise architecture/export without network access.
        for name in ("efficientnetb0", "mobilenetv3small"):
            with self.subTest(backbone=name):
                keras.backend.clear_session()
                config = read_transfer_config(ROOT / "configs" / f"{name}.json")
                config.update(image_size=32, dense_units=[8])
                full, encoder, backbone, head = build_transfer_model(config, weights=None)
                sample = np.full((1, 32, 32, 3), 0.5, dtype=np.float32)
                adapter = keras.Model(encoder.input, encoder.get_layer("to_255").output)
                np.testing.assert_allclose(adapter(sample).numpy(), 127.5)
                self.assertFalse(backbone.trainable)
                probabilities = full(sample, training=False).numpy()
                self.assertEqual(probabilities.shape, (1, 6))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
                np.testing.assert_allclose(probabilities, head(encoder(sample, training=False), training=False).numpy(), atol=1e-6)
                with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as directory:
                    path = Path(directory) / "export.keras"
                    full.save(path)
                    restored = keras.models.load_model(path, compile=False)
                    np.testing.assert_allclose(probabilities, restored(sample, training=False).numpy(), rtol=1e-5, atol=1e-6)
                unfreeze_last_layers(backbone, 20)
                self.assertTrue(backbone.trainable_weights)
                self.assertTrue(all(not layer.trainable for layer in backbone.layers if isinstance(layer, keras.layers.BatchNormalization)))

    def test_loader_preserves_baseline_and_supports_pretrained_size(self):
        baseline, _ = next(iter(load_split("val", 1, augment=False)))
        transfer, _ = next(iter(load_split("val", 1, augment=False, image_size=(224, 224))))
        self.assertEqual(tuple(baseline.shape), (1, 128, 128, 3))
        self.assertEqual(tuple(transfer.shape), (1, 224, 224, 3))
        self.assertGreaterEqual(float(np.min(transfer)), 0)
        self.assertLessEqual(float(np.max(transfer)), 1)

if __name__ == "__main__":
    unittest.main()
