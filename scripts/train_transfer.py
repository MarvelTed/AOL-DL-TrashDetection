"""Train one or both pretrained classifiers; all model artifacts remain local."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(ROOT))
from trashvision.transfer import read_transfer_config
from trashvision.transfer_training import train_transfer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["efficientnetb0", "mobilenetv3small", "both"], default="both")
    parser.add_argument("--config", type=Path, help="Custom config for a single-model run")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / ("transfer-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")))
    args = parser.parse_args()
    if args.model == "both" and args.config:
        parser.error("--config requires a single --model")
    for name in (["efficientnetb0", "mobilenetv3small"] if args.model == "both" else [args.model]):
        config = read_transfer_config(args.config or ROOT / "configs" / f"{name}.json")
        if config["backbone"] != name:
            parser.error("--model must match the backbone in the config")
        train_transfer(config, args.output_root / name)

if __name__ == "__main__":
    main()
