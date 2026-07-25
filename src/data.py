from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


AUTOTUNE = tf.data.AUTOTUNE
CLASS_NAMES = ["withmask", "withoutmask"]


def _find_directory(parent: Path, expected_name: str) -> Path:
    candidates = {
        path.name.lower().replace(" ", "").replace("_", ""): path
        for path in parent.iterdir()
        if path.is_dir()
    }
    key = expected_name.lower().replace(" ", "").replace("_", "")
    if key not in candidates:
        raise FileNotFoundError(
            f"Expected directory '{expected_name}' under {parent}"
        )
    return candidates[key]


def resolve_splits(data_dir: str | Path) -> Dict[str, Path]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    return {
        "train": _find_directory(data_dir, "Train"),
        "validation": _find_directory(data_dir, "Validation"),
        "test": _find_directory(data_dir, "Test"),
    }


def _ordered_class_names(split_dir: Path):
    available = {
        path.name.lower().replace(" ", "").replace("_", ""): path.name
        for path in split_dir.iterdir()
        if path.is_dir()
    }

    ordered = []
    for class_name in CLASS_NAMES:
        key = class_name.lower().replace(" ", "").replace("_", "")
        if key not in available:
            raise FileNotFoundError(
                f"Missing class folder '{class_name}' in {split_dir}"
            )
        ordered.append(available[key])

    return ordered


def _augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )


def _prepare(dataset, training: bool, use_augmentation: bool):
    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)

    if training and use_augmentation:
        augment = _augmentation()

        def preprocess(images, labels):
            images = tf.cast(images, tf.float32)
            images = augment(images, training=True)
            return rescale(images), labels
    else:
        def preprocess(images, labels):
            images = tf.cast(images, tf.float32)
            return rescale(images), labels

    return dataset.map(preprocess, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


def load_datasets(
    data_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 128,
    use_augmentation: bool = True,
):
    splits = resolve_splits(data_dir)
    class_names = _ordered_class_names(splits["train"])

    common = dict(
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        color_mode="rgb",
        image_size=image_size,
        batch_size=batch_size,
    )

    train_raw = tf.keras.utils.image_dataset_from_directory(
        splits["train"],
        shuffle=True,
        seed=42,
        **common,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        splits["validation"],
        shuffle=False,
        **common,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        splits["test"],
        shuffle=False,
        **common,
    )

    return (
        _prepare(train_raw, True, use_augmentation),
        _prepare(val_raw, False, False),
        _prepare(test_raw, False, False),
    )


def compute_class_weights(data_dir: str | Path) -> Dict[int, float]:
    train_dir = resolve_splits(data_dir)["train"]
    class_names = _ordered_class_names(train_dir)

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    labels = []

    for class_index, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in valid_extensions
        )
        labels.extend([class_index] * count)

    if not labels:
        raise ValueError(f"No training images found under {train_dir}")

    labels_array = np.asarray(labels)
    classes = np.unique(labels_array)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels_array,
    )
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}
