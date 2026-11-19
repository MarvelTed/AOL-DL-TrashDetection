"""Copy a verified trained model and metadata into an explicit deployment bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

def package_model(source, destination, replace=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    metadata_path = source.parent / "metadata.json"
    if not source.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Provide a trained model with adjacent metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if len(metadata.get("class_names", [])) != 6 or metadata.get("normalization") != "float32 / 255":
        raise ValueError("Unexpected model metadata")
    if destination.exists() and any(destination.iterdir()) and not replace:
        raise FileExistsError("Bundle exists; choose another directory or pass --replace")
    destination.mkdir(parents=True, exist_ok=True)
    for original, name in ((source, "model.keras"), (metadata_path, "metadata.json")):
        target = destination / name
        temporary = destination / (name + ".part")
        shutil.copyfile(original, temporary)
        temporary.replace(target)
    info = {"model_family": metadata.get("model_family", "custom_cnn"),
            "class_names": metadata["class_names"], "image_size": metadata["image_size"],
            "model_sha256": hashlib.sha256((destination / "model.keras").read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256((destination / "metadata.json").read_bytes()).hexdigest()}
    (destination / "bundle.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "deployment/model")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    source = args.model
    if source is None:
        pointer = json.loads((ROOT / "artifacts/selected_model.json").read_text(encoding="utf-8"))
        source = ROOT / pointer["model_path"]
    print(json.dumps(package_model(source, args.output, args.replace), indent=2))

if __name__ == "__main__":
    main()
