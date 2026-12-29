"""Preprocessing utilities: stratified split, StandardScaler, and artifact persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.data_loader import LABEL_MAP, PROJECT_ROOT

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
METADATA_PATH = ARTIFACTS_DIR / "feature_metadata.json"
SPLIT_PATH = ARTIFACTS_DIR / "test_split.joblib"


def preprocess_and_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, Dict[str, Any]]:
    """Split data with stratification, fit StandardScaler on train only, and save artifacts."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.values)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    logger.info(
        "Stratified split complete: train=%d samples, test=%d samples (test_size=%.2f, random_state=%d)",
        len(X_train_df),
        len(X_test_df),
        test_size,
        random_state,
    )

    # Fit scaler strictly on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df.values)
    X_test_scaled = scaler.transform(X_test_df.values)

    feature_names = list(X.columns)
    feature_stats = {
        col: {
            "min": float(X_train_df[col].min()),
            "max": float(X_train_df[col].max()),
            "mean": float(X_train_df[col].mean()),
            "std": float(X_train_df[col].std()),
        }
        for col in feature_names
    }

    metadata: Dict[str, Any] = {
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "classes": [int(c) for c in label_encoder.classes_],
        "feature_stats": feature_stats,
        "test_size": test_size,
        "random_state": random_state,
    }

    if save_artifacts:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, artifacts_dir / "scaler.joblib")
        joblib.dump(
            {
                "X_test_scaled": X_test_scaled,
                "y_test": y_test,
                "feature_names": feature_names,
            },
            artifacts_dir / "test_split.joblib",
        )
        with open(artifacts_dir / "feature_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved preprocessing artifacts to %s", artifacts_dir)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, metadata
