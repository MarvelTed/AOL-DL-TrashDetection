"""Editable Keras CNN: change these layers or configs/baseline.json."""
import json
from pathlib import Path
import keras
from trashvision.data import IMAGE_SIZE

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/baseline.json"

def validate_config(config):
    required = {"conv_filters", "kernel_size", "dense_units", "dropout", "pooling",
                "activation", "learning_rate", "batch_size", "epochs", "patience",
                "augment", "class_weight", "seed"}
    missing, unknown = required - config.keys(), config.keys() - required
    if missing or unknown:
        raise ValueError(f"Config keys missing={sorted(missing)}, unknown={sorted(unknown)}")
    for key in ("conv_filters", "dense_units"):
        if not isinstance(config[key], list) or not config[key] or any(type(value) is not int or value < 1 for value in config[key]):
            raise ValueError(f"{key} must be a nonempty list of positive integers")
    for key in ("kernel_size", "batch_size", "epochs"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "patience"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    if not 0 < config["learning_rate"] < float("inf"):
        raise ValueError("learning_rate must be positive and finite")
    if config["pooling"] not in ("flatten", "global_average"):
        raise ValueError("pooling must be flatten or global_average")
    if not isinstance(config["activation"], str):
        raise ValueError("activation must be a Keras activation name")
    for key in ("augment", "class_weight"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    return dict(config)

def read_config(path=DEFAULT_CONFIG):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))

def build_model(config, num_classes):
    """Construct random-initialized layers; all architecture choices stay here."""
    config = validate_config(config)
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2")
    model = keras.Sequential(name="trash_cnn")
    model.add(keras.Input(shape=(*IMAGE_SIZE, 3), name="rgb_image"))
    for index, filters in enumerate(config["conv_filters"], start=1):
        model.add(keras.layers.Conv2D(
            filters, config["kernel_size"], activation=config["activation"],
            padding="valid", name=f"conv_{index}"))
        model.add(keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{index}"))
    if config["pooling"] == "flatten":
        model.add(keras.layers.Flatten(name="flatten"))
    else:
        model.add(keras.layers.GlobalAveragePooling2D(name="global_average"))
    for index, units in enumerate(config["dense_units"], start=1):
        model.add(keras.layers.Dense(units, activation=config["activation"], name=f"dense_{index}"))
    model.add(keras.layers.Dropout(config["dropout"], name="dropout"))
    model.add(keras.layers.Dense(num_classes, activation="softmax", name="material"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model
