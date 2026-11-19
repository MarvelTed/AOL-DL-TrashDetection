"""Read the fixed manifest and stream RGB batches without caching the full dataset."""
import csv
import json
from pathlib import Path
import tensorflow as tf
import keras

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
IMAGE_SIZE = (128, 128)

def load_split(split, batch_size=16, augment=True, seed=42, image_size=IMAGE_SIZE):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val, or test")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with (PROCESSED / "manifest.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["split"] == split]
    if not rows:
        raise ValueError(f"No rows for {split}; run scripts/prepare_trashnet.py first")
    if len(image_size) != 2 or any(type(v) is not int or v < 1 for v in image_size):
        raise ValueError('image_size must contain two positive integers')
    paths = [str(ROOT / row["path"]) for row in rows]
    labels = [int(row["label"]) for row in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == "train":
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    def decode(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, image_size, method="bilinear")
        return tf.cast(image, tf.float32) / 255.0, tf.cast(label, tf.int32)
    dataset = dataset.map(decode, num_parallel_calls=2).batch(batch_size)
    if split == "train" and augment:
        augmentation = keras.Sequential([
            keras.layers.RandomFlip("horizontal", seed=seed),
            keras.layers.RandomRotation(0.1, seed=seed + 1),
            keras.layers.RandomZoom(0.1, seed=seed + 2),
        ])
        dataset = dataset.map(
            lambda images, labels: (tf.clip_by_value(augmentation(images, training=True), 0.0, 1.0), labels),
            num_parallel_calls=1)
    # Validation and test are never shuffled or augmented.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.with_options(options).prefetch(1)

def class_names():
    return json.loads((PROCESSED / "class_names.json").read_text(encoding="utf-8"))
