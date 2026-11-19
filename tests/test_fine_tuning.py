"""Exercise the optional fine-tuning stage without network or full-dataset training."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('KERAS_HOME', str(ROOT / '.tools/keras'))
os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import tensorflow as tf
import keras
from trashvision.transfer import read_transfer_config, build_transfer_model
from trashvision.transfer_training import train_transfer

class FineTuningTests(unittest.TestCase):
    def test_optional_stage_exports_a_model_and_never_reads_test(self):
        config = read_transfer_config(ROOT / 'configs/mobilenetv3small.json')
        config.update(image_size=32, dense_units=[8], epochs=1, feature_views=1,
                      fine_tune_epochs=1, fine_tune_layers=20, batch_size=3)
        samples = np.random.default_rng(42).uniform(0, 1, (6, 32, 32, 3)).astype('float32')
        labels = np.arange(6, dtype='int32')
        seen = []
        captured = {}
        def local_data(split, batch_size, **kwargs):
            self.assertIn(split, ('train', 'val'))
            seen.append(split)
            options = tf.data.Options()
            options.threading.private_threadpool_size = 1
            return tf.data.Dataset.from_tensor_slices((samples, labels)).batch(batch_size).with_options(options)
        def local_model(cfg, num_classes):
            parts = build_transfer_model(cfg, num_classes, weights=None)
            bn = [layer for layer in parts[2].layers if isinstance(layer, keras.layers.BatchNormalization)]
            captured['layers'] = bn
            captured['means'] = [layer.moving_mean.numpy().copy() for layer in bn]
            captured['variances'] = [layer.moving_variance.numpy().copy() for layer in bn]
            return parts
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as directory:
            with patch('trashvision.transfer_training.load_split', side_effect=local_data), patch('trashvision.transfer_training.build_transfer_model', side_effect=local_model):
                result = train_transfer(config, directory)
            self.assertTrue(result['save_reload_verified'])
            self.assertFalse(result['test_set_evaluated'])
            self.assertEqual(len(result['fine_tune_history']['loss']), 1)
            self.assertTrue((Path(directory) / 'best.keras').exists())
        self.assertNotIn('test', seen)
        for layer, mean, variance in zip(captured['layers'], captured['means'], captured['variances']):
            self.assertFalse(layer.trainable)
            np.testing.assert_array_equal(layer.moving_mean.numpy(), mean)
            np.testing.assert_array_equal(layer.moving_variance.numpy(), variance)

if __name__ == '__main__':
    unittest.main()
