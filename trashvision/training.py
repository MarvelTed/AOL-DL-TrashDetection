"""Train using validation macro-F1; the held-out test set is not loaded here."""
import csv
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import keras
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from trashvision.data import ROOT, IMAGE_SIZE, class_names, load_split
from trashvision.model import build_model, validate_config

def metrics_from_predictions(actual, probabilities, names):
    actual, probabilities = np.asarray(actual), np.asarray(probabilities)
    if len(actual) == 0 or probabilities.shape != (len(actual), len(names)):
        raise ValueError("Expected nonempty labels and one class-score row per example")
    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced nonfinite class scores")
    predicted = probabilities.argmax(axis=1)
    labels = list(range(len(names)))
    report = classification_report(actual, predicted, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    return {
        "samples": len(actual),
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {name: report[name] for name in names},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "class_names": list(names),
        "confusion_matrix_axes": "rows=actual, columns=predicted",
    }

def evaluate_classifier(model, dataset, names):
    actual, probabilities = [], []
    for images, labels in dataset:
        actual.extend(labels.numpy().tolist())
        probabilities.extend(model(images, training=False).numpy().tolist())
    return metrics_from_predictions(actual, probabilities, names)

class ValidationMacroF1(keras.callbacks.Callback):
    """Run before checkpoint/early stopping so they can monitor val_macro_f1."""
    def __init__(self, dataset, names):
        super().__init__()
        self.dataset, self.names = dataset, names

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            raise RuntimeError("Keras did not supply epoch logs")
        metrics = evaluate_classifier(self.model, self.dataset, self.names)
        logs["val_macro_f1"] = metrics["macro_f1"]
        print(f"Epoch {epoch + 1}: validation macro-F1={metrics['macro_f1']:.4f}", flush=True)

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def plot_results(history, metrics, output):
    fig = Figure(figsize=(15, 4))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for key, title, ax in zip(("loss", "accuracy"), ("Cross-entropy", "Accuracy"), axes[:2]):
        ax.plot(history[key], label="train")
        ax.plot(history["val_" + key], label="validation")
        ax.set(xlabel="Epoch (zero-based)", title=title)
        ax.legend()
    axes[2].plot(history["val_macro_f1"], label="validation macro-F1")
    axes[2].set(xlabel="Epoch (zero-based)", title="Checkpoint selection")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    fig.clear()
    fig = Figure(figsize=(8, 7))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    matrix = np.asarray(metrics["confusion_matrix"])
    chart = ax.imshow(matrix, cmap="Blues")
    names = metrics["class_names"]
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names,
           yticklabels=names, xlabel="Predicted", ylabel="Actual",
           title="Validation confusion matrix (selected checkpoint)")
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment('right')
    for row in range(len(names)):
        for col in range(len(names)):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    fig.colorbar(chart, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "validation_confusion_matrix.png", dpi=150)
    fig.clear()

def train_baseline(config, output_dir, extra_callbacks=None):
    """Train a fresh CNN; save the best full checkpoint plus metrics and metadata."""
    config = validate_config(config)
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Choose a new run directory.")
    output.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    keras.utils.set_random_seed(config["seed"])
    tf.config.experimental.enable_op_determinism()
    names = class_names()
    train = load_split("train", config["batch_size"], augment=config["augment"], seed=config["seed"])
    val = load_split("val", config["batch_size"], augment=False, seed=config["seed"])
    model = build_model(config, len(names))
    model.summary()
    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    (output / "model_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    write_json(output / "config.json", config)
    weights = None
    if config["class_weight"]:
        with (ROOT / "data/processed/manifest.csv").open(newline="", encoding="utf-8") as source:
            train_rows = [row for row in csv.DictReader(source) if row["split"] == "train"]
        counts = np.bincount([int(row["label"]) for row in train_rows], minlength=len(names))
        weights = {index: len(train_rows) / (len(names) * int(count)) for index, count in enumerate(counts)}
    callbacks = [
        ValidationMacroF1(val, names),
        *list(extra_callbacks or []),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.ModelCheckpoint(output / "best.keras", monitor="val_macro_f1",
                                        mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                      patience=config["patience"], verbose=1),
        keras.callbacks.CSVLogger(output / "history.csv"),
    ]
    started = time.perf_counter()
    fit = model.fit(train, validation_data=val, epochs=config["epochs"],
                    callbacks=callbacks, class_weight=weights, shuffle=False, verbose=2)
    history = {key: [float(value) for value in values] for key, values in fit.history.items()}
    if not all(np.isfinite(values).all() for values in history.values()):
        raise RuntimeError("Training produced nonfinite metrics; this run is not valid.")
    best_epoch = int(np.argmax(history["val_macro_f1"])) + 1
    selected = keras.models.load_model(output / "best.keras")
    validation = evaluate_classifier(selected, val, names)
    np.testing.assert_allclose(validation["macro_f1"], history["val_macro_f1"][best_epoch - 1], atol=1e-7)
    sample_images, _ = next(iter(val.take(1)))
    expected = selected(sample_images, training=False).numpy()
    reloaded = keras.models.load_model(output / "best.keras")
    np.testing.assert_allclose(expected, reloaded(sample_images, training=False).numpy(), rtol=1e-5, atol=1e-6)
    summary = json.loads((ROOT / "data/processed/summary.json").read_text(encoding="utf-8"))
    result = {
        "config": config, "parameter_count": model.count_params(),
        "epochs_completed": len(history["loss"]), "best_epoch": best_epoch,
        "selection_metric": "val_macro_f1", "selection_mode": "max",
        "validation": validation, "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "test_set_evaluated": False, "save_reload_verified": True,
        "manifest_sha256": hashlib.sha256((ROOT / "data/processed/manifest.csv").read_bytes()).hexdigest(),
        "dataset_archive_sha256": summary["archive_sha256"],
        "versions": {name: version(name) for name in ("tensorflow", "keras", "numpy", "scikit-learn")},
        "scope": "Initial baseline, selected and assessed on validation data; not a held-out test or camera result.",
    }
    metadata = {
        "class_names": names, "image_size": list(IMAGE_SIZE), "color_mode": "RGB",
        "normalization": "float32 / 255", "resize": "TensorFlow bilinear",
        "input_shape": [None, *IMAGE_SIZE, 3], "label_encoding": "integer",
        "config": config, "selection_metric": "val_macro_f1", "best_epoch": best_epoch,
        "manifest_sha256": result["manifest_sha256"],
        "decision_threshold": None,
    }
    write_json(output / "metadata.json", metadata)
    write_json(output / "metrics.json", result)
    plot_results(history, validation, output)
    print(f"Saved best checkpoint and reports to {output}", flush=True)
    print(f"Validation accuracy={validation['accuracy']:.4f}, macro-F1={validation['macro_f1']:.4f}; test set untouched.", flush=True)
    return result
