"""Predict a single picture using the selected local model."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import json
import sys
sys.path.insert(0, str(ROOT))
from trashvision.predict import ImagePredictor, InvalidImage

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, help="Override the selected .keras model; requires companion metadata.json")
    args = parser.parse_args()
    try:
        result = ImagePredictor(args.model).predict_file(args.image)
    except (InvalidImage, FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Prediction failed: {error}\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
