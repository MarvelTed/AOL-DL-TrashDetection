"""Exercise real imports, prepared data, one disposable training batch, and model reload."""
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import tensorflow as tf
import keras
import cv2
import wandb
from trashvision.data import load_split, class_names

def main():
    keras.utils.set_random_seed(42)
    names = class_names()
    assert len(names) == 6
    batches = {}
    for split in ("train", "val", "test"):
        images, labels = next(iter(load_split(split, batch_size=4)))
        assert images.shape == (4, 128, 128, 3)
        assert np.isfinite(images.numpy()).all()
        assert 0 <= float(tf.reduce_min(images)) <= float(tf.reduce_max(images)) <= 1
        assert set(labels.numpy()).issubset(set(range(6)))
        batches[split] = {"shape": images.shape.as_list(), "labels": labels.numpy().tolist()}
    # Check that the actual backend can train and save, not just import.
    # This disposable 2-image check is not the baseline model or an accuracy result.
    images, labels = next(iter(load_split("train", batch_size=2, augment=False)))
    model = keras.Sequential([
        keras.Input((128, 128, 3)),
        keras.layers.Conv2D(4, 3, activation="relu"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(6, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    loss = float(model.train_on_batch(images, labels))
    assert np.isfinite(loss)
    expected = model.predict(images, verbose=0)
    with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as directory:
        target = Path(directory) / "smoke.keras"
        model.save(target)
        restored = keras.models.load_model(target)
        np.testing.assert_allclose(expected, restored.predict(images, verbose=0), rtol=1e-5, atol=1e-6)
    report = {
        "python": sys.version.split()[0], "backend": keras.backend.backend(),
        "packages": {name: version(name) for name in ("tensorflow", "keras", "numpy", "pillow", "scikit-learn", "matplotlib", "opencv-python", "wandb", "ipykernel", "jupyterlab", "imagehash")},
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "batch_checks": batches, "disposable_training_loss": loss,
        "save_reload_predictions_match": True,
        "note": "No baseline training or accuracy evaluation was performed; no W&B login/upload or webcam capture was attempted."
    }
    target = ROOT / "project-planning/environment-check.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
