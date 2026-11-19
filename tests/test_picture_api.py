"""Real model/file/API checks; no camera and no external service are involved."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import io
import unittest
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient
from trashvision.api import create_app
from trashvision.predict import preprocess_picture, InvalidImage

class PictureTests(unittest.TestCase):
    def test_rgb_normalization_and_invalid_files(self):
        stream = io.BytesIO()
        Image.new("RGB", (3, 5), (255, 0, 0)).save(stream, format="PNG")
        pixels = preprocess_picture(stream.getvalue(), (8, 8)).numpy()
        self.assertEqual(pixels.shape, (1, 8, 8, 3))
        np.testing.assert_allclose(pixels[0, 0, 0], [1, 0, 0])
        for contents in (b"", b"not a picture"):
            with self.assertRaises(InvalidImage):
                preprocess_picture(contents, (8, 8))

    def test_exif_orientation_and_alpha_conversion(self):
        stream = io.BytesIO()
        image = Image.new("RGB", (2, 3))
        image.putpixel((0, 0), (255, 0, 0))
        exif = Image.Exif()
        exif[274] = 6
        image.save(stream, format="PNG", exif=exif)
        pixels = preprocess_picture(stream.getvalue(), (2, 3)).numpy()
        np.testing.assert_allclose(pixels[0, 0, 2], [1, 0, 0])
        stream = io.BytesIO()
        Image.new("RGBA", (2, 2), (0, 255, 0, 255)).save(stream, format="PNG")
        converted = preprocess_picture(stream.getvalue(), (2, 2)).numpy()
        np.testing.assert_allclose(converted[0, 0, 0], [0, 1, 0])

    @unittest.skipUnless((ROOT / "artifacts/baseline/best.keras").exists(), "Requires the local baseline artifact")
    def test_real_upload_and_bad_requests(self):
        model = ROOT / "artifacts/baseline/best.keras"
        picture = ROOT / "data/raw/dataset-resized/cardboard/cardboard1.jpg"
        with TestClient(create_app(model)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            with picture.open("rb") as source:
                response = client.post("/predict", files={"file": ("item.jpg", source, "image/jpeg")})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(len(result["class_scores"]), 6)
            self.assertIn(result["label"], result["class_scores"])
            self.assertAlmostEqual(sum(result["class_scores"].values()), 1, places=5)
            self.assertEqual(client.post("/predict", files={"file": ("bad.jpg", b"invalid", "image/jpeg")}).status_code, 400)
            self.assertEqual(client.post("/predict").status_code, 422)
            self.assertEqual(client.post("/predict", files={"file": ("large.jpg", b"x" * (10 * 1024 * 1024 + 1), "image/jpeg")}).status_code, 413)

if __name__ == "__main__":
    unittest.main()
