"""Data validation, leakage-safe features, metrics, and preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "SalePrice"

# These are identifiers or transaction outcomes unavailable at listing time.
EXCLUDED_FEATURES = frozenset(
    {"Id", "MoSold", "YrSold", "SaleType", "SaleCondition", TARGET}
)


def validate_training_data(data: pd.DataFrame) -> None:
    """Raise a clear error unless the frame can be used as labeled training data."""
    if data.empty:
        raise ValueError("Training data is empty.")
    if not data.columns.is_unique:
        raise ValueError("Training data contains duplicate column names.")
    if TARGET not in data.columns:
        raise ValueError(f"Training data must include the {TARGET!r} target column.")

    prices = pd.to_numeric(data[TARGET], errors="coerce")
    if prices.isna().any() or not np.isfinite(prices.to_numpy()).all():
        raise ValueError(f"{TARGET} must contain only finite numeric values.")
    if (prices <= 0).any():
        raise ValueError(f"{TARGET} must be greater than zero for RMSLE.")


def listing_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return only property/listing-time inputs, excluding target and sale outcomes."""
    features = data.drop(
        columns=[name for name in EXCLUDED_FEATURES if name in data.columns],
        errors="ignore",
    )
    if features.shape[1] == 0:
        raise ValueError("No listing-time features remain after excluding leakage columns.")
    return features


def data_quality_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize shape, duplicates, missingness, and target distribution."""
    validate_training_data(data)
    target = data[TARGET]
    missing = data.isna().sum().sort_values(ascending=False)
    return {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "duplicate_rows": int(data.duplicated().sum()),
        "target_median": float(target.median()),
        "target_mean": float(target.mean()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "missing_by_column": missing[missing > 0],
        "excluded_columns_present": sorted(
            (EXCLUDED_FEATURES - {TARGET}).intersection(data.columns)
        ),
    }


def rmsle(y_true: Any, y_pred: Any) -> float:
    """Compute RMSLE after clipping negative predictions to zero."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have matching shapes.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")
    if (actual < 0).any():
        raise ValueError("Actual prices cannot be negative when calculating RMSLE.")
    predicted = np.maximum(predicted, 0)
    return float(np.sqrt(np.mean(np.square(np.log1p(actual) - np.log1p(predicted)))))


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return RMSLE and dollar-scale RMSE/MAE for a set of predictions."""
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return {
        "rmsle": rmsle(actual, predicted),
        "rmse_dollars": float(root_mean_squared_error(actual, predicted)),
        "mae_dollars": float(mean_absolute_error(actual, predicted)),
    }


def make_preprocessor() -> ColumnTransformer:
    """Build fold-safe imputation, scaling, and one-hot encoding."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )
