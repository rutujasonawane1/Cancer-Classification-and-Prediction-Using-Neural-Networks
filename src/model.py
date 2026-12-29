"""Keras MLP neural network definition for binary breast cancer classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logger = logging.getLogger(__name__)


def build_mlp_model(
    input_dim: int,
    hidden_units: Sequence[int] = (64, 32),
    dropout_rate: float = 0.3,
    activation: str = "relu",
    use_batch_norm: bool = True,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a configurable Sequential MLP for binary classification."""
    model = keras.Sequential(name="breast_cancer_mlp")
    model.add(layers.Input(shape=(input_dim,), name="features"))

    for idx, units in enumerate(hidden_units, start=1):
        model.add(layers.Dense(units, activation=activation, name=f"dense_{idx}"))
        if use_batch_norm:
            model.add(layers.BatchNormalization(name=f"batch_norm_{idx}"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_{idx}"))

    model.add(layers.Dense(1, activation="sigmoid", name="output_malignant_prob"))

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )

    logger.info(
        "Built model '%s': input_dim=%d, hidden_units=%s, activation=%s, "
        "batch_norm=%s, dropout=%.2f, loss=binary_crossentropy, optimizer=Adam(lr=%.5f)",
        model.name,
        input_dim,
        list(hidden_units),
        activation,
        use_batch_norm,
        dropout_rate,
        learning_rate,
    )
    summary_lines: List[str] = []
    model.summary(print_fn=summary_lines.append)
    logger.info("Model architecture:\n%s", "\n".join(summary_lines))
    return model


def get_callbacks(
    checkpoint_path: Path,
    patience: int = 12,
    monitor: str = "val_loss",
) -> List[keras.callbacks.Callback]:
    """Create standard training callbacks (EarlyStopping and ModelCheckpoint)."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            save_best_only=True,
            verbose=0,
        ),
    ]
