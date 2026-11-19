"""Browser handoff and sweep configuration behavior."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import unittest
from unittest.mock import patch
import tempfile
from fastapi.testclient import TestClient
from trashvision.api import create_app, configured_origins
from trashvision.model import read_config
from trashvision.transfer import read_transfer_config
from trashvision.sweeps import trial_config
from scripts.package_deployment import package_model

class IntegrationTests(unittest.TestCase):
    def test_sweep_parameters_map_to_editable_architectures(self):
        base = read_transfer_config(ROOT / "configs/efficientnetb0.json")
        config = trial_config(base, {"head_units": 64, "learning_rate": 0.0005, "class_weight": True})
        self.assertEqual(config["dense_units"], [64])
        self.assertEqual(config["image_size"], 224)
        self.assertTrue(config["class_weight"])
        custom = trial_config(read_config(), {"first_filters": 16, "head_units": 128}, custom=True)
        self.assertEqual(custom["conv_filters"], [16, 64])
        self.assertEqual(custom["dense_units"], [128, 32])
        with self.assertRaises(ValueError):
            trial_config(base, {"image_size": 128})

    def test_cors_and_openapi_contract(self):
        app = create_app(allowed_origins=["http://localhost:5173"])
        # Preflight/schema do not require loading a model or entering lifespan.
        with patch("trashvision.api.ImagePredictor") as constructor:
            instance = constructor.return_value
            instance.model_name = "efficientnetb0"
            instance.names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
            with TestClient(app) as client:
                response = client.options("/predict", headers={
                    "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
                blocked = client.options("/predict", headers={
                    "Origin": "https://unlisted.example", "Access-Control-Request-Method": "POST"})
                self.assertEqual(blocked.status_code, 400)
                self.assertNotIn("access-control-allow-origin", blocked.headers)
                schema = client.get("/openapi.json").json()
                self.assertEqual(schema["paths"]["/predict"]["post"]["operationId"], "classify_picture")
                self.assertEqual(set(schema["components"]["schemas"]["PredictionResponse"]["required"]),
                                 {"label", "score", "class_scores", "model", "elapsed_ms", "score_note"})

    def test_origin_format_and_model_bundle_protection(self):
        self.assertEqual(configured_origins(["http://localhost:5173/"]), ["http://localhost:5173"])
        with self.assertRaises(ValueError):
            configured_origins(["localhost:5173"])
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as directory:
            destination = Path(directory) / "bundle"
            info = package_model(ROOT / "artifacts/baseline/best.keras", destination)
            self.assertEqual(len(info["class_names"]), 6)
            self.assertTrue((destination / "model.keras").exists())
            with self.assertRaises(FileExistsError):
                package_model(ROOT / "artifacts/baseline/best.keras", destination)

if __name__ == "__main__":
    unittest.main()
