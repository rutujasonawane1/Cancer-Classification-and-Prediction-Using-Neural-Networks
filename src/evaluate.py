"""Evaluation script for the trained Breast Cancer MLP model."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

from src.data_loader import LABEL_MAP, PROJECT_ROOT
from src.preprocess import ARTIFACTS_DIR, SPLIT_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a styled confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{LABEL_MAP[0]} (0)", f"{LABEL_MAP[1]} (1)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix plot to %s", output_path)


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, auc_score: float, output_path: Path) -> None:
    """Save the ROC curve plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, linewidth=2, label=f"MLP (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title("ROC Curve (Malignant = Positive Class 1)", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve plot to %s", output_path)


def evaluate(threshold: float = 0.5) -> Dict[str, Any]:
    """Evaluate the saved best model on the held-out test split."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python -m src.train' first."
        )
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Test split not found at {SPLIT_PATH}. Run 'python -m src.train' first."
        )

    model = keras.models.load_model(MODEL_PATH)
    split_data = joblib.load(SPLIT_PATH)
    X_test_scaled = split_data["X_test_scaled"]
    y_test = split_data["y_test"]

    y_prob = model.predict(X_test_scaled, verbose=0).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)

    metrics: Dict[str, Any] = {
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "test_samples": int(len(y_test)),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(cm, FIGURES_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, y_prob, roc_auc, FIGURES_DIR / "roc_curve.png")

    print("\n=== Test Set Evaluation ===")
    print(f"Samples   : {len(y_test)}")
    print(f"Accuracy  : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\nConfusion Matrix (rows=True, cols=Pred | 0=Benign, 1=Malignant):")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[f"{LABEL_MAP[0]} (0)", f"{LABEL_MAP[1]} (1)"],
        )
    )
    return metrics


if __name__ == "__main__":
    evaluate()
