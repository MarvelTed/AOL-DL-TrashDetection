"""Record validation comparisons and select a local picture classifier."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import sys
import shutil
import numpy as np
import keras
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
sys.path.insert(0, str(ROOT))
from trashvision.predict import ImagePredictor
from trashvision.training import write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "artifacts/transfer-comparison")
    parser.add_argument("--recorded-date", default=datetime.now(timezone.utc).date().isoformat())
    args = parser.parse_args()
    args.runs_root = args.runs_root.resolve()
    reports = ROOT / "reports"
    runs = {"custom_cnn": ROOT / "artifacts/baseline",
            "efficientnetb0": args.runs_root / "efficientnetb0",
            "mobilenetv3small": args.runs_root / "mobilenetv3small"}
    with (ROOT / "data/processed/manifest.csv").open(newline="", encoding="utf-8") as source:
        sample_row = next(row for row in csv.DictReader(source) if row["split"] == "val")
    sample = (ROOT / sample_row["path"]).read_bytes()
    manifest_hash = hashlib.sha256((ROOT / "data/processed/manifest.csv").read_bytes()).hexdigest()
    records = []
    for name, run in runs.items():
        metrics_path = run / "metrics.json"
        if name == "custom_cnn" and not metrics_path.exists():
            metrics_path = reports / "baseline.json"
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if result["manifest_sha256"] != manifest_hash:
            raise ValueError(f"{name} used a different manifest")
        checkpoint = run / "best.keras"
        processing = None
        if checkpoint.exists():
            predictor = ImagePredictor(checkpoint)
            for _ in range(3):
                predictor.predict_bytes(sample)
            timings = [predictor.predict_bytes(sample)["elapsed_ms"] for _ in range(20)]
            processing = {"median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
                          "repetitions": 20, "scope": "Warm picture decode, EXIF, RGB, resize and forward; excludes upload/network/startup. Same validation JPEG for all models."}
            del predictor
            keras.backend.clear_session()
            gc.collect()
        metrics = result["validation"]
        record = {
            "name": name, "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"],
            "validation_trash_recall": metrics["per_class"]["trash"]["recall"],
            "validation_min_class_recall": min(v["recall"] for v in metrics["per_class"].values()),
            "parameter_count": result["parameter_count"],
            "image_size": 128 if name == "custom_cnn" else result["config"]["image_size"],
            "epochs_completed": result.get("epochs_completed", result.get("head_epochs_completed")),
            "selected_epoch": result.get("selected_epoch", result.get("best_epoch", result.get("best_head_epoch"))),
            "training_elapsed_seconds": result["elapsed_seconds"], "picture_processing": processing,
            "checkpoint_available": checkpoint.exists(),
            "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.exists() else None,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.exists() else None,
            "model_path": checkpoint.relative_to(ROOT).as_posix(),
            "test_set_evaluated": result["test_set_evaluated"],
        }
        records.append(record)
        if name != "custom_cnn":
            snapshot = dict(result, checked_date=args.recorded_date,
                            checkpoint_location=record["model_path"], checkpoint_sha256=record["checkpoint_sha256"])
            write_json(reports / f"{name}.json", snapshot)
            for filename in ("learning_curves.png", "validation_confusion_matrix.png"):
                shutil.copyfile(run / filename, reports / f"{name}_{filename}")
    selected = max((r for r in records if r["checkpoint_available"]), key=lambda r: r["validation_macro_f1"])
    comparison = {
        "recorded_date": args.recorded_date, "selection_metric": "validation_macro_f1",
        "selected_model": selected["name"], "models": records, "manifest_sha256": manifest_hash,
        "scope": "Same classes/partitions. Custom CNN: random initialization, 128px, fresh augmentation each epoch. Pretrained: ImageNet, 224px, frozen encoder, clean plus one fixed augmented view per training image, editable head. Not a matched-budget or architecture-only ablation.",
        "test_set_evaluated": False,
    }
    write_json(reports / "transfer_comparison.json", comparison)
    write_json(ROOT / "artifacts/selected_model.json", {
        "model_path": selected["model_path"], "model_family": selected["name"],
        "selection_metric": "validation_macro_f1", "validation_macro_f1": selected["validation_macro_f1"],
        "manifest_sha256": manifest_hash,
    })
    lines = [
        "# Pretrained classifier comparison and picture input", "",
        f"Recorded: {args.recorded_date}. Models trained locally; commits remain local.", "",
        f"**Default picture classifier: {selected['name']}**, selected using validation macro-F1.", "",
        "| Model | Input | Validation accuracy | Macro-F1 | Trash recall | Parameters | Warm picture p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in records:
        p95 = f"{row['picture_processing']['p95_ms']:.1f} ms" if row["picture_processing"] else "not measured"
        lines.append(f"| {row['name']} | {row['image_size']} x {row['image_size']} | {row['validation_accuracy']:.2%} | {row['validation_macro_f1']:.4f} | {row['validation_trash_recall']:.1%} | {row['parameter_count']:,} | {p95} |")
    fence = chr(96) * 3
    lines += ["", "All results use the same 378 validation images and six-class mapping. Test data remains reserved. These are checkpoint-selection results, not held-out test accuracy or a guarantee on submitted pictures.", "",
        "Pretrained encoders process a clean and one seeded augmented view per training image, cached once. Editable Dense(128), Dropout(0.3), and six-class softmax heads train on 3,530 feature rows. Views stay fixed across head epochs. No backbone fine-tuning was performed in these runs. Saved models include the [0, 1] to [0, 255] adapter before built-in preprocessing.", "",
        "The baseline uses 128px inputs and a different training/augmentation strategy. Differences reflect initialization, input size, architecture and training strategy together. This is not an architecture-only comparison. Training time includes feature extraction. Warm picture processing excludes startup and HTTP transfer; it is not a video benchmark.", "",
        "The application accepts one picture containing one main item and returns a material label, top score, six scores, model name and observed processing time. It does not predict boxes or multiple items. A readable non-trash image may still receive a material label; there is no background/unknown training class.", "",
        "## Local use", "", fence + "powershell",
        ".\\.venv\\Scripts\\python.exe scripts/serve_images.py", fence, "",
        "Open http://127.0.0.1:8000/docs, expand POST /predict, click Try it out, choose an image, and execute.", "",
        fence + "powershell", '.\\.venv\\Scripts\\python.exe scripts/predict_image.py "C:\\path\\to\\picture.jpg"', fence, "",
        "Use --model artifacts/transfer-comparison/mobilenetv3small/best.keras on either command to choose that model. Selection is stored locally in artifacts/selected_model.json. Model binaries and caches are ignored by Git; metadata.json must remain beside each model.", "",
        "## Evidence", "", "Full metrics: [comparison](transfer_comparison.json), [EfficientNetB0](efficientnetb0.json), [MobileNetV3Small](mobilenetv3small.json), [custom CNN](baseline.json).", "",
        "![Validation comparison](transfer_comparison.png)", "",
        "![EfficientNetB0 validation confusion matrix](efficientnetb0_validation_confusion_matrix.png)", "",
        "![MobileNetV3Small validation confusion matrix](mobilenetv3small_validation_confusion_matrix.png)", "",
        "References: [Keras transfer learning](https://keras.io/guides/transfer_learning/), [EfficientNet preprocessing](https://keras.io/api/applications/efficientnet/efficientnet_models/), [MobileNetV3](https://keras.io/api/applications/mobilenet/mobilenet_models/)."]
    (reports / "transfer_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig = Figure(figsize=(10, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = np.arange(len(records))
    ax.bar(x - 0.18, [r["validation_accuracy"] for r in records], 0.36, label="Validation accuracy")
    ax.bar(x + 0.18, [r["validation_macro_f1"] for r in records], 0.36, label="Validation macro-F1")
    ax.set(xticks=x, xticklabels=[r["name"] for r in records], ylim=(0, 1),
           ylabel="Score", title="TrashNet validation comparison (not held-out test results)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "transfer_comparison.png", dpi=150)
    print(json.dumps(comparison, indent=2))

if __name__ == "__main__":
    main()
