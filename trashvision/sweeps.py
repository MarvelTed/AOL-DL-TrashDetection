"""W&B trial helpers with verified, immutable frozen feature reuse."""
from pathlib import Path
import gc
import hashlib
import json
import keras
import numpy as np
from trashvision.data import ROOT, class_names, load_split
from trashvision.model import validate_config
from trashvision.training import metrics_from_predictions, evaluate_classifier, write_json, plot_results
from trashvision.transfer import validate_transfer_config, compile_classifier, compose_classifier
from trashvision.transfer_training import feature_dataset, callbacks_for

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def trial_config(base, sampled, custom=False):
    config = dict(base)
    for key, value in sampled.items():
        if key == "head_units":
            config["dense_units"] = [int(value), 32] if custom else [int(value)]
        elif key == "first_filters" and custom:
            config["conv_filters"] = [int(value), int(value) * 4]
        else:
            config[key] = value
    if not custom:
        for key in ("backbone", "image_size", "feature_views", "seed", "fine_tune_epochs"):
            if config[key] != base[key]:
                raise ValueError(f"Re-extract features or use image training before changing cached field: {key}")
    return validate_config(config) if custom else validate_transfer_config(config)

def load_frozen_cache(source, backbone):
    """Validate the initial frozen encoder, cached labels, dimensions and image preprocessing."""
    source = Path(source).resolve()
    result = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    config = result["config"]
    if result.get("best_stage") != "frozen_head" or config["fine_tune_epochs"] != 0:
        raise ValueError("Reuse a frozen-head source run, not a fine-tuned checkpoint")
    if config["backbone"] != backbone or metadata["class_names"] != class_names():
        raise ValueError("Cache backbone/class metadata mismatch")
    if result["manifest_sha256"] != digest(ROOT / "data/processed/manifest.csv"):
        raise ValueError("Cache was created from a different split manifest")
    from importlib.metadata import version
    for package in ("keras", "tensorflow"):
        if result["versions"][package] != version(package):
            raise ValueError(f"Re-extract frozen features after changing {package}")
    full = keras.models.load_model(source / "best.keras", compile=False)
    encoder = full.get_layer(f"{backbone}_encoder")
    encoder.trainable = False
    with np.load(source / "feature_cache.npz", allow_pickle=False) as cache:
        arrays = {key: cache[key] for key in ("train_features", "train_labels", "val_features", "val_labels")}
    import csv
    with (ROOT / "data/processed/manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    train_labels = [int(row["label"]) for row in manifest if row["split"] == "train"]
    expected_val = np.asarray([int(row["label"]) for row in manifest if row["split"] == "val"])
    np.testing.assert_array_equal(arrays["val_labels"], expected_val)
    np.testing.assert_array_equal(np.bincount(arrays["train_labels"], minlength=6),
                                 np.bincount(train_labels, minlength=6) * config["feature_views"])
    if arrays["train_features"].shape != (len(train_labels) * config["feature_views"], encoder.output_shape[-1]):
        raise ValueError("Cached feature shape mismatch")
    if arrays["val_features"].shape != (len(expected_val), encoder.output_shape[-1]):
        raise ValueError("Cached validation shape mismatch")
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Cache contains nonfinite values")
    images, _ = next(iter(load_split("val", 4, augment=False, image_size=(config["image_size"],) * 2)))
    np.testing.assert_allclose(encoder(images, training=False).numpy(), arrays["val_features"][:4], rtol=1e-4, atol=1e-5)
    identity = {"source": source.relative_to(ROOT).as_posix(), "manifest_sha256": result["manifest_sha256"],
                "feature_cache_sha256": digest(source / "feature_cache.npz"),
                "source_model_sha256": digest(source / "best.keras"), "backbone": backbone,
                "image_size": config["image_size"], "feature_views": config["feature_views"],
                "seed": config["seed"], "versions": result["versions"],
                "policy": result["feature_policy"],
                "validation": "Labels/counts/shapes/hash/version checked; four cached validation vectors reproduced from source encoder. Source training views are reused unchanged."}
    del full
    gc.collect()
    return config, encoder, arrays, identity

class WandbEpochLogger(keras.callbacks.Callback):
    def __init__(self, run):
        super().__init__()
        self.run = run

    def on_epoch_end(self, epoch, logs=None):
        self.run.log({"epoch": epoch + 1, **{key: float(value) for key, value in (logs or {}).items()}})
        if logs and "val_macro_f1" in logs:
            self.run.summary["best_val_macro_f1"] = max(float(logs["val_macro_f1"]),
                self.run.summary.get("best_val_macro_f1", -1.0))

def train_cached_head(config, arrays, output_dir, run=None):
    """Fresh head/optimizer per trial. No encoder update, feature extraction or test loading."""
    config = validate_transfer_config(config)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Trial directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(config["seed"])
    head = keras.Sequential(name="trash_head")
    head.add(keras.Input((arrays["train_features"].shape[-1],)))
    for index, units in enumerate(config["dense_units"], 1):
        head.add(keras.layers.Dense(units, activation="relu", name=f"head_dense_{index}"))
    head.add(keras.layers.Dropout(config["dropout"], name="head_dropout"))
    head.add(keras.layers.Dense(6, activation="softmax", name="material"))
    compile_classifier(head, config["learning_rate"])
    train = feature_dataset(arrays["train_features"], arrays["train_labels"], config["batch_size"], config["seed"], training=True)
    val = feature_dataset(arrays["val_features"], arrays["val_labels"], config["batch_size"], config["seed"])
    weights = None
    if config["class_weight"]:
        counts = np.bincount(arrays["train_labels"], minlength=6)
        weights = {i: len(arrays["train_labels"]) / (6 * int(count)) for i, count in enumerate(counts)}
    callbacks = callbacks_for(val, class_names(), output / "best_head.keras", output / "history.csv", config)
    if run is not None:
        callbacks.insert(1, WandbEpochLogger(run))
    fit = head.fit(train, validation_data=val, epochs=config["epochs"], callbacks=callbacks,
                   class_weight=weights, shuffle=False, verbose=2)
    history = {key: [float(value) for value in values] for key, values in fit.history.items()}
    if not all(np.isfinite(values).all() for values in history.values()):
        raise RuntimeError("Nonfinite trial metrics")
    selected = keras.models.load_model(output / "best_head.keras")
    metrics = evaluate_classifier(selected, val, class_names())
    best_epoch = int(np.argmax(history["val_macro_f1"])) + 1
    np.testing.assert_allclose(metrics["macro_f1"], max(history["val_macro_f1"]), atol=1e-7)
    result = {"config": config, "best_epoch": best_epoch, "epochs_completed": len(history["loss"]),
              "validation": metrics, "history": history, "test_set_evaluated": False,
              "selection_metric": "best_val_macro_f1", "trial_type": "frozen_feature_head"}
    write_json(output / "metrics.json", result)
    write_json(output / "config.json", config)
    del head, selected
    gc.collect()
    return result

def export_sweep_winner(encoder, winner_dir, source, destination, config):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    head = keras.models.load_model(Path(winner_dir) / "best_head.keras")
    full = compose_classifier(encoder, head)
    full.save(destination / "best.keras")
    metadata = json.loads((Path(source) / "metadata.json").read_text(encoding="utf-8"))
    metadata.update(config=config, selection_metric="best_val_macro_f1", best_stage="swept_frozen_head")
    result = json.loads((Path(winner_dir) / "metrics.json").read_text(encoding="utf-8"))
    metadata["selected_epoch"] = result["best_epoch"]
    write_json(destination / "metadata.json", metadata)
    size = config["image_size"]
    val_images = load_split("val", min(config["batch_size"], 4), augment=False, image_size=(size, size))
    restored = keras.models.load_model(destination / "best.keras", compile=False)
    print("Verifying exported classifier on validation images in bounded batches...", flush=True)
    full_metrics = evaluate_classifier(restored, val_images, class_names())
    print("Cached head macro-F1:", result["validation"]["macro_f1"], "exported:", full_metrics["macro_f1"], flush=True)
    np.testing.assert_allclose(full_metrics["macro_f1"], result["validation"]["macro_f1"], atol=1e-7)
    sample, _ = next(iter(val_images))
    np.testing.assert_allclose(full(sample[:1], training=False).numpy(),
                               restored(sample[:1], training=False).numpy(), rtol=1e-5, atol=1e-6)
    result["validation"] = full_metrics
    result["save_reload_verified"] = True
    write_json(destination / "metrics.json", result)
    plot_results(result["history"], full_metrics, destination)
    return result
