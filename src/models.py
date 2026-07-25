from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers


NUM_CLASSES = 2


def _conv_block(
    x: tf.Tensor,
    filters: int,
    block: int,
    use_batch_norm: bool,
    use_pooling: bool,
    use_dropout: bool,
) -> tf.Tensor:
    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        activation=None if use_batch_norm else "relu",
        kernel_initializer="he_normal",
        name=f"block_{block}_conv",
    )(x)

    if use_batch_norm:
        x = layers.BatchNormalization(name=f"block_{block}_bn")(x)
        x = layers.Activation("relu", name=f"block_{block}_relu")(x)

    if use_pooling:
        x = layers.MaxPooling2D(2, name=f"block_{block}_pool")(x)

    if use_dropout:
        x = layers.Dropout(0.25, name=f"block_{block}_dropout")(x)

    return x


def _head(x: tf.Tensor) -> tf.Tensor:
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.50, name="dense_dropout")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    return layers.Dense(NUM_CLASSES, activation="softmax", name="prediction")(x)


def _build(
    input_shape,
    use_batch_norm: bool,
    use_pooling: bool,
    use_dropout: bool,
    name: str,
) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs

    for block, filters in enumerate((32, 64, 128), start=1):
        x = _conv_block(
            x,
            filters,
            block,
            use_batch_norm=use_batch_norm,
            use_pooling=use_pooling,
            use_dropout=use_dropout,
        )

    return Model(inputs, _head(x), name=name)


def build_architecture_1(input_shape=(224, 224, 3)) -> Model:
    return _build(
        input_shape,
        use_batch_norm=True,
        use_pooling=True,
        use_dropout=True,
        name="face_mask_architecture_1",
    )


def build_architecture_2(input_shape=(224, 224, 3)) -> Model:
    return _build(
        input_shape,
        use_batch_norm=False,
        use_pooling=True,
        use_dropout=True,
        name="face_mask_architecture_2",
    )


def build_architecture_3(input_shape=(224, 224, 3)) -> Model:
    return _build(
        input_shape,
        use_batch_norm=True,
        use_pooling=False,
        use_dropout=True,
        name="face_mask_architecture_3",
    )


def build_architecture_4(input_shape=(224, 224, 3)) -> Model:
    return _build(
        input_shape,
        use_batch_norm=True,
        use_pooling=True,
        use_dropout=False,
        name="face_mask_architecture_4",
    )


def build_model(
    architecture: int,
    input_shape=(224, 224, 3),
    learning_rate: float = 1e-3,
) -> Model:
    builders = {
        1: build_architecture_1,
        2: build_architecture_2,
        3: build_architecture_3,
        4: build_architecture_4,
    }

    if architecture not in builders:
        raise ValueError("architecture must be one of: 1, 2, 3, 4")

    model = builders[architecture](input_shape=input_shape)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
