"""Data loading and cleaning utilities for the Breast Cancer Wisconsin dataset.

Label convention used across the entire project:
    0 -> Benign (Non-Cancerous)
    1 -> Malignant (Cancerous)

Note: scikit-learn's load_breast_cancer() defaults to 0=malignant, 1=benign.
When loading from scikit-learn, labels are explicitly inverted so that
0=Benign and 1=Malignant.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"
TARGET_COL = "target"
LABEL_MAP = {0: "Benign", 1: "Malignant"}

CORE_MEASUREMENTS = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "symmetry",
]


def _load_from_csv(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load dataset from a local CSV file.

    Supports either:
    - A numeric 'target' column already encoded as 0=Benign, 1=Malignant
    - A 'diagnosis' column with 'B'/'M' or 'Benign'/'Malignant' values
    """
    df = pd.read_csv(csv_path)
    logger.info("Loaded dataset from local CSV: %s (shape=%s)", csv_path, df.shape)

    # Drop common non-feature ID/empty columns if present
    for col in ["id", "ID", "Unnamed: 32"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    if TARGET_COL in df.columns:
        y = df[TARGET_COL].copy()
        X = df.drop(columns=[TARGET_COL])
    elif "diagnosis" in df.columns:
        raw_y = df["diagnosis"].astype(str).str.strip().str.upper()
        mapping = {"B": 0, "BENIGN": 0, "M": 1, "MALIGNANT": 1}
        if not set(raw_y.unique()).issubset(mapping.keys()):
            raise ValueError(f"Unsupported diagnosis values: {raw_y.unique().tolist()}")
        y = raw_y.map(mapping).astype(int)
        X = df.drop(columns=["diagnosis"])
    else:
        raise ValueError(
            f"CSV at {csv_path} must contain either a '{TARGET_COL}' or 'diagnosis' column."
        )

    return X, y


def _load_from_sklearn() -> Tuple[pd.DataFrame, pd.Series]:
    """Load the Breast Cancer Wisconsin dataset from scikit-learn and remap labels."""
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    # sklearn uses 0=malignant, 1=benign -> invert to 0=Benign, 1=Malignant
    y = (1 - dataset.target).astype(int)
    y.name = TARGET_COL
    logger.info(
        "Loaded Breast Cancer Wisconsin dataset from scikit-learn (shape=%s). "
        "Labels remapped to 0=Benign, 1=Malignant.",
        X.shape,
    )
    return X, y


def clean_dataset(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Handle missing values (median imputation) and drop duplicate records."""
    # Ensure all feature columns are numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    missing_before = int(X.isna().sum().sum()) + int(y.isna().sum())
    if missing_before > 0:
        logger.warning("Found %d missing value(s). Dropping missing targets and imputing feature medians.", missing_before)
        valid_mask = y.notna()
        X = X.loc[valid_mask].copy()
        y = y.loc[valid_mask].copy()
        medians = X.median(numeric_only=True)
        X = X.fillna(medians)
    else:
        logger.info("Missing value check: 0 missing values found.")

    combined = X.copy()
    combined[TARGET_COL] = y.values
    dup_count = int(combined.duplicated().sum())
    if dup_count > 0:
        logger.warning("Found %d duplicate record(s). Dropping duplicates.", dup_count)
        combined = combined.drop_duplicates().reset_index(drop=True)
    else:
        logger.info("Duplicate check: 0 duplicate records found.")

    X_clean = combined.drop(columns=[TARGET_COL])
    y_clean = combined[TARGET_COL].astype(int)
    return X_clean, y_clean


def load_data(csv_path: Path | str | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Load, remap, inspect, and clean the Breast Cancer Wisconsin dataset."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_CSV_PATH
    if path.exists():
        X, y = _load_from_csv(path)
    else:
        if csv_path is not None:
            logger.warning("CSV path %s not found; falling back to scikit-learn dataset.", path)
        X, y = _load_from_sklearn()

    X_clean, y_clean = clean_dataset(X, y)

    class_counts = y_clean.value_counts().sort_index().to_dict()
    readable_counts = {f"{k} ({LABEL_MAP.get(k, k)})": v for k, v in class_counts.items()}
    logger.info(
        "Dataset ready: %d samples, %d features. Class distribution: %s",
        X_clean.shape[0],
        X_clean.shape[1],
        readable_counts,
    )
    return X_clean, y_clean
