"""Reusable TensorFlow autoencoder training and scoring helpers.

TensorFlow is imported only when training or loading an autoencoder so the
rest of the application can run when the optional model artifact is absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_autoencoder(input_dimension: int):
    if input_dimension < 1:
        raise ValueError("input_dimension must be positive.")
    from tensorflow import keras
    from tensorflow.keras import layers
    inputs = keras.Input(shape=(input_dimension,), name="sensor_features")
    encoded = layers.Dense(32, activation="relu")(inputs)
    encoded = layers.Dense(16, activation="relu")(encoded)
    bottleneck = layers.Dense(8, activation="relu", name="bottleneck")(encoded)
    decoded = layers.Dense(16, activation="relu")(bottleneck)
    decoded = layers.Dense(32, activation="relu")(decoded)
    outputs = layers.Dense(input_dimension, activation="linear")(decoded)
    model = keras.Model(inputs, outputs, name="aws_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return model


def train_autoencoder(
    train_values: np.ndarray,
    validation_values: np.ndarray,
    *,
    epochs: int = 60,
    batch_size: int = 128,
    patience: int = 8,
    random_seed: int = 42,
):
    """Train on training rows, stop on validation loss, and restore best weights."""
    train = np.asarray(train_values, dtype=np.float32)
    validation = np.asarray(validation_values, dtype=np.float32)
    if train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]:
        raise ValueError("Training and validation matrices must share a 2D feature schema.")
    if min(len(train), len(validation)) < 1 or not np.isfinite(train).all() or not np.isfinite(validation).all():
        raise ValueError("Training and validation data must be non-empty and finite.")
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("epochs, batch_size, and patience must be positive.")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(random_seed)
    model = build_autoencoder(train.shape[1])
    callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(train, train, validation_data=(validation, validation), epochs=epochs,
                        batch_size=batch_size, shuffle=True, callbacks=[callback], verbose=1)
    return model, history


def reconstruction_errors(model, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Scoring values must be a finite 2D array.")
    reconstructed = model.predict(matrix, verbose=0)
    contributions = np.square(matrix - reconstructed)
    return np.mean(contributions, axis=1), contributions


def select_validation_threshold(validation_errors: np.ndarray, percentile: float = 99.0) -> float:
    errors = np.asarray(validation_errors, dtype=float)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Validation reconstruction errors must be a finite non-empty vector.")
    if not 0 < percentile < 100:
        raise ValueError("percentile must be between 0 and 100.")
    return float(np.percentile(errors, percentile))


def score_autoencoder(model, frame: pd.DataFrame, feature_columns: list[str], threshold: float) -> pd.DataFrame:
    missing = [column for column in feature_columns if column not in frame]
    if missing:
        raise ValueError(f"Missing autoencoder features: {missing}")
    errors, contributions = reconstruction_errors(model, frame[feature_columns].to_numpy())
    result = frame.copy()
    result["ae_reconstruction_error"] = errors
    result["ae_anomaly"] = errors > float(threshold)
    for index, feature in enumerate(feature_columns):
        result[f"ae_{feature}_error_contribution"] = contributions[:, index]
    return result
