"""Prediction CLI and importable inference utility for Breast Cancer MLP.

Outputs:
    class_id         : 0 (Benign) or 1 (Malignant)
    prediction       : "Benign" or "Malignant"
    malignant_prob   : Probability of class 1 (Malignant)
    confidence       : Probability of the predicted class
    warnings         : Any out-of-range feature warnings relative to training data
"""

from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

from src.data_loader import LABEL_MAP, load_data
from src.preprocess import ARTIFACTS_DIR, METADATA_PATH, SCALER_PATH

MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load and cache the trained model, scaler, and feature metadata."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Required artifacts are missing. Run 'python -m src.train' first."
        )
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, scaler, metadata


def _validate_and_convert(
    features: Union[Sequence[float], np.ndarray, Dict[str, float]],
    metadata: Dict[str, Any],
) -> tuple[np.ndarray, List[str]]:
    """Validate feature count, numeric values, and check training min/max bounds."""
    feature_names: List[str] = metadata["feature_names"]
    expected = len(feature_names)
    warnings: List[str] = []

    if isinstance(features, dict):
        missing = [name for name in feature_names if name not in features]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing[:5]} (total missing: {len(missing)})")
        values = np.array([float(features[name]) for name in feature_names], dtype=np.float64)
    else:
        arr = np.asarray(features, dtype=np.float64).ravel()
        if arr.shape[0] != expected:
            raise ValueError(
                f"Expected {expected} features ({feature_names[0]} ... {feature_names[-1]}), "
                f"got {arr.shape[0]}."
            )
        values = arr

    if not np.all(np.isfinite(values)):
        raise ValueError("Input features contain NaN or infinite values.")

    stats = metadata.get("feature_stats", {})
    for name, val in zip(feature_names, values):
        if name in stats:
            fmin, fmax = stats[name]["min"], stats[name]["max"]
            if val < fmin or val > fmax:
                warnings.append(
                    f"{name}={val:.4g} is outside training range [{fmin:.4g}, {fmax:.4g}]"
                )

    return values.reshape(1, -1), warnings


def predict_tumor(
    features: Union[Sequence[float], np.ndarray, Dict[str, float]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Predict whether a tumor is Benign (0) or Malignant (1) from 30 features."""
    model, scaler, metadata = _load_artifacts()
    X_raw, warnings = _validate_and_convert(features, metadata)
    X_scaled = scaler.transform(X_raw)

    malignant_prob = float(model.predict(X_scaled, verbose=0).ravel()[0])
    class_id = 1 if malignant_prob >= threshold else 0
    confidence = malignant_prob if class_id == 1 else (1.0 - malignant_prob)

    return {
        "class_id": class_id,
        "prediction": LABEL_MAP[class_id],
        "malignant_prob": round(malignant_prob, 4),
        "benign_prob": round(1.0 - malignant_prob, 4),
        "confidence": round(confidence, 4),
        "warnings": warnings,
    }


def _run_sample() -> None:
    """Run predictions on one Benign and one Malignant sample from the dataset."""
    X, y = load_data()
    benign_idx = int(y[y == 0].index[0])
    malignant_idx = int(y[y == 1].index[0])

    for name, idx in [("Sample Benign Record", benign_idx), ("Sample Malignant Record", malignant_idx)]:
        result = predict_tumor(X.iloc[idx].to_dict())
        true_label = LABEL_MAP[int(y.iloc[idx])]
        print(f"\n--- {name} (True Label: {true_label}) ---")
        print(json.dumps(result, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict tumor class using trained MLP.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", action="store_true", help="Run built-in demo predictions.")
    group.add_argument(
        "--input-json",
        type=str,
        help="Path to a JSON file containing a 30-element list or {feature: value} dict.",
    )
    group.add_argument(
        "--input-csv",
        type=str,
        help="Path to a CSV file containing one or more rows of 30 features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.sample:
        _run_sample()
    elif args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        print(json.dumps(predict_tumor(payload), indent=2))
    elif args.input_csv:
        df = pd.read_csv(args.input_csv)
        results = [predict_tumor(row.to_dict()) for _, row in df.iterrows()]
        print(json.dumps(results, indent=2))
