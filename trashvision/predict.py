"""Single-image inference shared by the command line and local upload API."""
import io
import json
import os
from pathlib import Path
import threading
import time
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import keras
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

class InvalidImage(ValueError):
    pass

def preprocess_picture(contents, image_size):
    if not contents:
        raise InvalidImage("The uploaded image is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise InvalidImage("The image exceeds the 10 MiB limit.")
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in ("JPEG", "PNG", "WEBP"):
                raise InvalidImage("Use a JPEG, PNG, or WebP picture.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("The image exceeds the 25-megapixel limit.")
            oriented = ImageOps.exif_transpose(image)
            rgb = np.asarray(oriented.convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImage("The file is not a readable image.") from error
    pixels = tf.image.resize(tf.convert_to_tensor(rgb), image_size, method="bilinear")
    return tf.expand_dims(tf.cast(pixels, tf.float32) / 255.0, axis=0)

def resolve_model_path(explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.environ.get("TRASHVISION_MODEL"):
        return Path(os.environ["TRASHVISION_MODEL"]).expanduser().resolve()
    pointer = ROOT / "artifacts/selected_model.json"
    if pointer.exists():
        selected = json.loads(pointer.read_text(encoding="utf-8"))
        return (ROOT / selected["model_path"]).resolve()
    return ROOT / "artifacts/baseline/best.keras"

class ImagePredictor:
    def __init__(self, model_path=None):
        self.model_path = resolve_model_path(model_path)
        metadata_path = self.model_path.parent / "metadata.json"
        if not self.model_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("A trained .keras model and companion metadata.json are required. Train a model or set TRASHVISION_MODEL.")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.names = self.metadata["class_names"]
        self.image_size = tuple(self.metadata["image_size"])
        if len(self.names) != 6 or len(set(self.names)) != 6:
            raise ValueError("Expected six unique TrashNet classes in model metadata.")
        if self.metadata["normalization"] != "float32 / 255":
            raise ValueError("Unsupported model preprocessing contract.")
        self.model = keras.models.load_model(self.model_path, compile=False)
        if tuple(self.model.input_shape[1:]) != (*self.image_size, 3) or self.model.output_shape[-1] != len(self.names):
            raise ValueError("Model shapes and metadata disagree.")
        self.model_name = self.metadata.get("model_family", "custom_cnn")
        self._lock = threading.Lock()
        self._forward = tf.function(
            lambda batch: self.model(batch, training=False),
            input_signature=[tf.TensorSpec((1, *self.image_size, 3), tf.float32)])
        self._forward(tf.zeros((1, *self.image_size, 3), tf.float32)).numpy()

    def predict_bytes(self, contents):
        started = time.perf_counter()
        pixels = preprocess_picture(contents, self.image_size)
        with self._lock:
            scores = self._forward(pixels).numpy()[0]
        if not np.isfinite(scores).all() or scores.shape != (6,):
            raise RuntimeError("The model returned invalid scores.")
        predicted = int(np.argmax(scores))
        return {
            "label": self.names[predicted],
            "score": float(scores[predicted]),
            "class_scores": {name: float(score) for name, score in zip(self.names, scores)},
            "model": self.model_name,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "score_note": "Model scores are not calibrated probabilities of correctness.",
        }

    def predict_file(self, path):
        with Path(path).open("rb") as source:
            contents = source.read(MAX_IMAGE_BYTES + 1)
        return self.predict_bytes(contents)
