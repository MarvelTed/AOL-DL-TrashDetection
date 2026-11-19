"""Run: .venv/Scripts/python.exe scripts/train_baseline.py --output artifacts/baseline"""
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trashvision.model import DEFAULT_CONFIG, read_config
from trashvision.training import train_baseline

def main():
    parser = argparse.ArgumentParser(description="Train an editable CNN; select by validation macro-F1.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / ("baseline-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--epochs", type=int, help="Override the configuration's epoch limit")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.epochs is not None:
        config["epochs"] = args.epochs
    train_baseline(config, args.output)

if __name__ == "__main__":
    main()
