"""Small serializable Keras models; TensorFlow is used for training, never required for controls."""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np

from .calibration import SubjectStandardizer
from .data import WindowDataset
from .splits import ExperimentPartition


def build_encoder(
    input_shape: tuple[int, int], representation: str, embedding_dim: int = 16,
) -> keras.Model:
    if len(input_shape) != 2 or min(input_shape) < 1 or embedding_dim < 1:
        raise ValueError("input_shape and embedding_dim must be positive")
    inputs = keras.Input(shape=input_shape, name="eeg")
    if representation == "bands":
        x = keras.layers.Flatten()(inputs)
        x = keras.layers.Dense(64, activation="elu")(x)
    elif representation == "raw":
        if input_shape[1] < 16:
            raise ValueError("raw windows require at least 16 samples")
        x = keras.layers.Permute((2, 1))(inputs)
        x = keras.layers.Conv1D(16, 9, strides=2, padding="same", activation="elu")(x)
        x = keras.layers.SeparableConv1D(24, 7, padding="same", activation="elu")(x)
        x = keras.layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError("representation must be 'bands' or 'raw'")
    embeddings = keras.layers.Dense(embedding_dim, name="embedding")(x)
    return keras.Model(inputs, embeddings, name=f"{representation}_encoder")


class KerasEncoder:
    def __init__(self, model: keras.Model, batch_size: int = 128):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.batch_size = batch_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            raise ValueError("cannot encode an empty batch")
        return np.concatenate([
            keras.ops.convert_to_numpy(self.model(x[start:start + self.batch_size], training=False))
            for start in range(0, len(x), self.batch_size)
        ])

    def save(self, path: str | Path) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str | Path) -> KerasEncoder:
        return cls(keras.models.load_model(path, compile=False, safe_mode=True))


def _standardize_subjects(data: WindowDataset, indices: np.ndarray) -> np.ndarray:
    x = data.x[indices].copy()
    subjects = data.subjects[indices]
    for subject in np.unique(subjects):
        rows = subjects == subject
        x[rows] = SubjectStandardizer().fit(x[rows]).transform(x[rows])
    return x


def train_encoder(
    data: WindowDataset, partition: ExperimentPartition,
    epochs: int = 20, batch_size: int = 32, seed: int = 0,
) -> tuple[KerasEncoder, dict[str, list[float]]]:
    """Supervised pretraining; early stopping uses only a separate source subject."""
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("Training requires KERAS_BACKEND=tensorflow and the neural dependency extra")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    partition.validate(data)
    keras.utils.set_random_seed(seed)
    encoder = build_encoder(data.x.shape[1:], data.representation)
    scores = keras.layers.Dense(4, name="source_logits")(encoder.output)
    model = keras.Model(encoder.input, scores)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = model.fit(
        _standardize_subjects(data, partition.train), data.labels[partition.train],
        validation_data=(
            _standardize_subjects(data, partition.validation), data.labels[partition.validation],
        ),
        epochs=epochs, batch_size=batch_size, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True,
        )],
    )
    return KerasEncoder(encoder), {
        key: [float(value) for value in values] for key, values in history.history.items()
    }


def fit_linear_head(
    embeddings: np.ndarray, labels: np.ndarray, epochs: int = 10, seed: int = 0,
) -> keras.Model:
    """Fixed-step target-head baseline; no target test labels or early stopping."""
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("Linear-head training requires the TensorFlow backend")
    if (
        embeddings.ndim != 2 or len(embeddings) == 0 or not np.isfinite(embeddings).all()
        or labels.shape != (len(embeddings),) or labels.dtype.kind not in "iu"
        or not np.array_equal(np.unique(labels), np.arange(4)) or epochs < 1
    ):
        raise ValueError("need finite embeddings, four-class labels, and positive epochs")
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(embeddings.shape[1],))
    model = keras.Model(inputs, keras.layers.Dense(4)(inputs))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    model.fit(embeddings, labels, epochs=epochs, batch_size=min(32, len(labels)), verbose=0)
    return model
