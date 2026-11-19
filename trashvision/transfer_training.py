"""Frozen-feature training with an optional image-based fine-tuning stage."""
import csv
import gc
import hashlib
import json
import time
from pathlib import Path
from importlib.metadata import version
import keras
import numpy as np
import tensorflow as tf
from trashvision.data import ROOT, class_names, load_split
from trashvision.training import ValidationMacroF1, evaluate_classifier, metrics_from_predictions, plot_results, write_json
from trashvision.transfer import build_transfer_model, compose_classifier, compile_classifier, unfreeze_last_layers, validate_transfer_config

def feature_dataset(features, labels, batch_size, seed, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((features, labels))
    if training:
        dataset = dataset.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.batch(batch_size).with_options(options).prefetch(1)

def extract_features(encoder, config, split, augmented=False, seed=None):
    size = config["image_size"]
    dataset = load_split(split, config["batch_size"], augment=augmented,
                         seed=config["seed"] if seed is None else seed, image_size=(size, size))
    @tf.function(input_signature=[tf.TensorSpec((None, size, size, 3), tf.float32)])
    def encode(images):
        return encoder(images, training=False)
    features, labels = [], []
    for batch, (images, targets) in enumerate(dataset, start=1):
        features.append(encode(images).numpy())
        labels.append(targets.numpy())
        if batch == 1 or batch % 25 == 0:
            print(f"{config['backbone']}: {split} augmented={augmented}, encoded batch {batch}", flush=True)
    return np.concatenate(features), np.concatenate(labels)

def callbacks_for(dataset, names, checkpoint, csv_path, config, threshold=None):
    return [
        ValidationMacroF1(dataset, names),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_macro_f1", mode="max",
                                        save_best_only=True, initial_value_threshold=threshold, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=config["patience"], verbose=1),
        keras.callbacks.CSVLogger(csv_path),
    ]

def train_transfer(config, output_dir):
    config = validate_transfer_config(config)
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    keras.utils.set_random_seed(config["seed"])
    tf.config.experimental.enable_op_determinism()
    names = class_names()
    write_json(output / "config.json", config)
    started = time.perf_counter()
    full, encoder, backbone, head = build_transfer_model(config, len(names))
    summary_lines = []
    full.summary(print_fn=lambda line: summary_lines.append(line))
    (output / "model_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    features, labels = [], []
    for view in range(config["feature_views"]):
        x, y = extract_features(encoder, config, "train", augmented=view > 0, seed=config["seed"] + view)
        features.append(x)
        labels.append(y)
    train_x, train_y = np.concatenate(features), np.concatenate(labels)
    del features, labels, x, y
    val_x, val_y = extract_features(encoder, config, "val")
    extraction_seconds = time.perf_counter() - started
    np.savez(output / "feature_cache.npz", train_features=train_x, train_labels=train_y,
             val_features=val_x, val_labels=val_y)
    train = feature_dataset(train_x, train_y, config["batch_size"], config["seed"], training=True)
    val = feature_dataset(val_x, val_y, config["batch_size"], config["seed"])
    weights = None
    if config["class_weight"]:
        counts = np.bincount(train_y, minlength=len(names))
        weights = {i: len(train_y) / (len(names) * int(count)) for i, count in enumerate(counts)}
    print(f"Training editable head on {len(train_y)} frozen feature rows.", flush=True)
    fit = head.fit(train, validation_data=val, epochs=config["epochs"], class_weight=weights,
                   callbacks=callbacks_for(val, names, output / "best_head.keras", output / "head_history.csv", config),
                   shuffle=False, verbose=2)
    history = {k: [float(v) for v in values] for k, values in fit.history.items()}
    if not all(np.isfinite(values).all() for values in history.values()):
        raise RuntimeError("Nonfinite head training history")
    best_epoch = int(np.argmax(history["val_macro_f1"])) + 1
    head = keras.models.load_model(output / "best_head.keras")
    frozen_metrics = evaluate_classifier(head, val, names)
    np.testing.assert_allclose(frozen_metrics["macro_f1"], history["val_macro_f1"][best_epoch - 1], atol=1e-7)
    full = compose_classifier(encoder, head)
    full.save(output / "best.keras")
    fine_history = None
    best_stage = "frozen_head"
    val_images = load_split("val", config["batch_size"], augment=False,
                            image_size=(config["image_size"], config["image_size"]))
    if config["fine_tune_epochs"]:
        unfreeze_last_layers(backbone, config["fine_tune_layers"])
        compile_classifier(full, config["fine_tune_learning_rate"])
        train_images = load_split("train", config["batch_size"], augment=True, seed=config["seed"],
                                  image_size=(config["image_size"], config["image_size"]))
        tuned = full.fit(train_images, validation_data=val_images,
                         epochs=config["fine_tune_epochs"], class_weight=weights,
                         callbacks=callbacks_for(val_images, names, output / "best.keras",
                            output / "fine_tune_history.csv", config, threshold=frozen_metrics["macro_f1"]),
                         shuffle=False, verbose=2)
        fine_history = {k: [float(v) for v in values] for k, values in tuned.history.items()}
        if not all(np.isfinite(values).all() for values in fine_history.values()):
            raise RuntimeError("Nonfinite fine-tuning history")
        if max(fine_history["val_macro_f1"]) > frozen_metrics["macro_f1"]:
            best_stage = "fine_tuned"
    selected_epoch = (int(np.argmax(fine_history["val_macro_f1"])) + 1 if best_stage == "fine_tuned" else best_epoch)
    selected = keras.models.load_model(output / "best.keras", compile=False)
    validation = evaluate_classifier(selected, val_images, names)
    if best_stage == "frozen_head":
        np.testing.assert_allclose(validation["macro_f1"], frozen_metrics["macro_f1"], atol=1e-7)
    sample, _ = next(iter(val_images))
    sample = sample[:1]
    expected = selected(sample, training=False).numpy()
    restored = keras.models.load_model(output / "best.keras", compile=False)
    np.testing.assert_allclose(expected, restored(sample, training=False).numpy(), rtol=1e-5, atol=1e-6)
    # Batch-one forward latency, after warm-up. Decode/resize and HTTP are excluded.
    @tf.function(input_signature=[tf.TensorSpec((1, config["image_size"], config["image_size"], 3), tf.float32)])
    def predict_one(images):
        return selected(images, training=False)
    for _ in range(3):
        predict_one(sample).numpy()
    timings = []
    for _ in range(20):
        mark = time.perf_counter()
        predict_one(sample).numpy()
        timings.append((time.perf_counter() - mark) * 1000)
    summary = json.loads((ROOT / "data/processed/summary.json").read_text(encoding="utf-8"))
    result = {
        "model_family": config["backbone"], "config": config,
        "parameter_count": selected.count_params(),
        "trainable_parameters_at_selection": int(sum(np.prod(w.shape) for w in selected.trainable_weights)),
        "head_epochs_completed": len(history["loss"]), "best_head_epoch": best_epoch,
        "best_stage": best_stage, "selected_epoch": selected_epoch, "validation": validation, "history": history,
        "fine_tune_history": fine_history, "selection_metric": "val_macro_f1",
        "extraction_seconds": extraction_seconds, "elapsed_seconds": time.perf_counter() - started,
        "cached_train_rows": len(train_y), "unique_training_images": len(train_y) // config["feature_views"],
        "feature_policy": "First training view clean; remaining views independently augmented once, then cached. Frozen encoder uses inference mode; validation is clean. Cached views do not change per epoch.",
        "test_set_evaluated": False, "save_reload_verified": True,
        "batch_one_forward_latency_ms": {"median": float(np.median(timings)), "p95": float(np.percentile(timings, 95)), "repetitions": 20,
                                         "scope": "Warm batch-one tf.function model forward only; excludes image decoding, resize and API."},
        "manifest_sha256": hashlib.sha256((ROOT / "data/processed/manifest.csv").read_bytes()).hexdigest(),
        "dataset_archive_sha256": summary["archive_sha256"],
        "versions": {name: version(name) for name in ("tensorflow", "keras", "numpy", "scikit-learn")},
        "scope": "Validation comparison using ImageNet initialization, 224px inputs and cached feature views; not controlled for pretraining, resolution or training budget versus the custom CNN."
    }
    metadata = {
        "model_family": config["backbone"], "pretrained_weights": "imagenet", "best_stage": best_stage,
        "selection_metric": "val_macro_f1", "selected_epoch": selected_epoch,
        "class_names": names, "image_size": [config["image_size"]] * 2,
        "color_mode": "RGB", "normalization": "float32 / 255",
        "resize": "TensorFlow bilinear", "input_shape": [None, config["image_size"], config["image_size"], 3],
        "preprocessing_inside_model": "Rescaling(255) followed by the backbone's built-in preprocessing",
        "config": config, "manifest_sha256": result["manifest_sha256"], "decision_threshold": None,
    }
    write_json(output / "metadata.json", metadata)
    write_json(output / "metrics.json", result)
    plot_results(history, validation, output)
    print(f"{config['backbone']}: validation accuracy={validation['accuracy']:.4f}, macro-F1={validation['macro_f1']:.4f}", flush=True)
    del full, encoder, backbone, head, selected, restored, train_x, val_x
    keras.backend.clear_session()
    gc.collect()
    return result
