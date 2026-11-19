"""Pretrained classifiers with an explicit [0, 1] RGB input contract."""
import json
import math
from pathlib import Path
import keras

BACKBONES = {"efficientnetb0": keras.applications.EfficientNetB0,
             "mobilenetv3small": keras.applications.MobileNetV3Small}

def validate_transfer_config(config):
    keys = {"backbone", "image_size", "dense_units", "dropout", "learning_rate",
            "batch_size", "epochs", "patience", "feature_views", "class_weight",
            "fine_tune_epochs", "fine_tune_layers", "fine_tune_learning_rate", "seed"}
    if set(config) != keys:
        raise ValueError(f"Config keys missing={sorted(keys - config.keys())}, unknown={sorted(config.keys() - keys)}")
    if config["backbone"] not in BACKBONES:
        raise ValueError("backbone must be efficientnetb0 or mobilenetv3small")
    for key in ("image_size", "batch_size", "epochs", "feature_views", "fine_tune_layers"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["image_size"] < 32:
        raise ValueError("image_size must be at least 32")
    for key in ("patience", "fine_tune_epochs", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if not isinstance(config["dense_units"], list) or any(type(v) is not int or v < 1 for v in config["dense_units"]):
        raise ValueError("dense_units must be a list of positive integers (or an empty list)")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    for key in ("learning_rate", "fine_tune_learning_rate"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if type(config["class_weight"]) is not bool:
        raise ValueError("class_weight must be true or false")
    return dict(config)

def read_transfer_config(path):
    return validate_transfer_config(json.loads(Path(path).read_text(encoding="utf-8")))

def compile_classifier(model, learning_rate):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

def compose_classifier(encoder, head):
    inputs = keras.Input(shape=encoder.input_shape[1:], name="rgb_image")
    return keras.Model(inputs, head(encoder(inputs, training=False)), name=f"{encoder.name}_classifier")

def build_transfer_model(config, num_classes=6, weights="imagenet"):
    """Return the full image classifier, frozen feature encoder, backbone, and editable head."""
    config = validate_transfer_config(config)
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be at least two")
    size = config["image_size"]
    backbone = BACKBONES[config["backbone"]](
        include_top=False, weights=weights, input_shape=(size, size, 3), pooling="avg")
    backbone.trainable = False
    inputs = keras.Input(shape=(size, size, 3), name="rgb_0_1")
    # Both selected Applications include their own preprocessing and expect [0, 255].
    # Keep this adapter in the exported model so clients always provide [0, 1].
    pixels = keras.layers.Rescaling(255.0, name="to_255")(inputs)
    encoder = keras.Model(inputs, backbone(pixels, training=False), name=f"{config['backbone']}_encoder")
    head = keras.Sequential(name="trash_head")
    head.add(keras.Input(shape=(encoder.output_shape[-1],)))
    for index, units in enumerate(config["dense_units"], start=1):
        head.add(keras.layers.Dense(units, activation="relu", name=f"head_dense_{index}"))
    head.add(keras.layers.Dropout(config["dropout"], name="head_dropout"))
    head.add(keras.layers.Dense(num_classes, activation="softmax", name="material"))
    compile_classifier(head, config["learning_rate"])
    return compose_classifier(encoder, head), encoder, backbone, head

def unfreeze_last_layers(backbone, count):
    """Fine-tune only the last count layers, keeping BatchNormalization frozen."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be positive")
    backbone.trainable = True
    start = max(0, len(backbone.layers) - count)
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= start and not isinstance(layer, keras.layers.BatchNormalization)
    if not backbone.trainable_weights:
        raise ValueError("No trainable weights selected; increase fine_tune_layers")
