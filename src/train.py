"""End-to-end training pipeline for Breast Cancer Classification MLP."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

from src.data_loader import PROJECT_ROOT, load_data
from src.model import build_mlp_model, get_callbacks
from src.preprocess import ARTIFACTS_DIR, preprocess_and_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"
HISTORY_PATH = REPORTS_DIR / "training_history.json"


def set_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_training_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    """Save side-by-side training/validation loss and accuracy curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Loss curve
    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    axes[0].set_title("Binary Crossentropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Accuracy curve
    axes[1].plot(epochs, history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[1].set_title("Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Breast Cancer MLP Training Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves to %s", output_path)


def train(
    csv_path: str | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_units: tuple[int, ...] = (64, 32),
    dropout_rate: float = 0.3,
    patience: int = 12,
    validation_split: float = 0.15,
    test_size: float = 0.2,
    seed: int = 42,
) -> None:
    """Run the full data loading, preprocessing, model building, and training pipeline."""
    set_seeds(seed)
    X, y = load_data(csv_path=csv_path)

    X_train_scaled, _X_test_scaled, y_train, _y_test, _scaler, _metadata = preprocess_and_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        save_artifacts=True,
        artifacts_dir=ARTIFACTS_DIR,
    )

    model = build_mlp_model(
        input_dim=X_train_scaled.shape[1],
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        use_batch_norm=True,
        learning_rate=learning_rate,
    )

    callbacks = get_callbacks(checkpoint_path=MODEL_PATH, patience=patience)

    logger.info(
        "Starting training: epochs=%d, batch_size=%d, validation_split=%.2f, patience=%d",
        epochs,
        batch_size,
        validation_split,
        patience,
    )
    fit_result = model.fit(
        X_train_scaled,
        y_train,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {k: [float(v) for v in vals] for k, vals in fit_result.history.items()}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)
    logger.info("Saved training history to %s", HISTORY_PATH)

    plot_training_curves(history_dict, FIGURES_DIR / "training_curves.png")
    logger.info("Best model saved to %s", MODEL_PATH)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Breast Cancer MLP classifier.")
    parser.add_argument("--csv", type=str, default=None, help="Optional path to local CSV dataset.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate.")
    parser.add_argument("--patience", type=int, default=12, help="EarlyStopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        dropout_rate=args.dropout,
        patience=args.patience,
        seed=args.seed,
    )
