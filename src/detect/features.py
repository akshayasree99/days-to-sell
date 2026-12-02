"""Leakage-checked feature construction for the Detect survival model."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.common.config import LISTING, PHOTO, PRICE

Bucket = Literal["photo", "listing", "price", "other"]
Encoding = Literal["ordinal", "onehot"]
VEHICLE_FEATURES = (
    "make",
    "model",
    "trim",
    "age_months",
    "mileage",
    "region",
    "season",
)
FEATURE_COLUMNS = tuple(dict.fromkeys((*PHOTO, *LISTING, *PRICE, *VEHICLE_FEATURES)))
CATEGORICAL_FEATURES = ("make", "model", "trim", "region", "season")
LEAKAGE_COLUMNS = frozenset(
    {
        "days_on_lot",
        "sold",
        "avg_daily_views",
        "price_fair_true",
        "true_tau",
        "latent_days_to_sell",
    }
)


class FeaturePipeline:
    """Encode categories on training rows only and preserve raw feature values."""

    def __init__(self, encoding: Encoding = "ordinal", scale_numeric: bool = False) -> None:
        if encoding not in {"ordinal", "onehot"}:
            raise ValueError("encoding must be 'ordinal' or 'onehot'.")
        if scale_numeric and encoding != "onehot":
            raise ValueError("Numeric scaling is supported with one-hot encoding only.")
        self.encoding = encoding
        self.scale_numeric = scale_numeric
        if encoding == "ordinal":
            self.encoder: OrdinalEncoder | OneHotEncoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            )
        else:
            self.encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64,
            )
        self.scaler = StandardScaler() if scale_numeric else None
        self._fitted = False
        self._pre_encoding_train: pd.DataFrame | None = None
        self.last_pre_encoding_: pd.DataFrame | None = None
        self.feature_names_: tuple[str, ...] = FEATURE_COLUMNS

    def __setstate__(self, state: dict[str, object]) -> None:
        """Load Phase 2 ordinal encoders saved before encoding modes were added."""
        self.__dict__.update(state)
        if not hasattr(self, "encoding"):
            self.encoding = "ordinal"
        if not hasattr(self, "scale_numeric"):
            self.scale_numeric = False
        if not hasattr(self, "scaler"):
            self.scaler = None

    @property
    def pre_encoding_(self) -> pd.DataFrame:
        """Raw training features, available for later grouped explanations."""
        if self._pre_encoding_train is None:
            raise RuntimeError("FeaturePipeline has not been fitted.")
        return self._pre_encoding_train.copy()

    @staticmethod
    def bucket_of(feature_name: str) -> Bucket:
        """Map a raw feature name to its configured Photo/Listing/Price bucket."""
        if feature_name in PHOTO:
            return "photo"
        if feature_name in LISTING:
            return "listing"
        if feature_name in PRICE:
            return "price"
        return "other"

    @staticmethod
    def validate_feature_matrix(matrix: pd.DataFrame) -> None:
        """Reject target, mediator, or ground-truth columns in a model matrix."""
        leaked = []
        for column in map(str, matrix.columns):
            normalized = column.lower()
            truth_name = (
                normalized in LEAKAGE_COLUMNS
                or normalized.startswith(("true_", "latent_"))
                or "ground_truth" in normalized
                or "price_fair_true" in normalized
            )
            if truth_name:
                leaked.append(column)
        if leaked:
            raise ValueError(
                "Forbidden target, mediator, or truth columns in feature matrix: "
                + ", ".join(sorted(set(leaked)))
            )

    def build_pre_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select exactly the declared model features before categorical encoding."""
        missing = [column for column in FEATURE_COLUMNS if column not in df]
        if missing:
            raise ValueError(
                "Feature input is missing required columns: " + ", ".join(missing)
            )
        matrix = df.loc[:, FEATURE_COLUMNS].copy()
        self.validate_feature_matrix(matrix)
        if matrix.isna().any().any():
            raise ValueError("Model features cannot contain null values.")
        return matrix

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit category encoding/scaling on training rows and return numeric features."""
        matrix = self.build_pre_encoding(df)
        encoded = self._encode(matrix, fit=True)
        self._fitted = True
        self._pre_encoding_train = matrix.copy()
        self.last_pre_encoding_ = matrix.copy()
        return encoded

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new rows without refitting category encodings."""
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform().")
        matrix = self.build_pre_encoding(df)
        self.last_pre_encoding_ = matrix.copy()
        return self._encode(matrix, fit=False)

    def _encode(self, matrix: pd.DataFrame, fit: bool) -> pd.DataFrame:
        categorical = matrix.loc[:, list(CATEGORICAL_FEATURES)].astype("string")
        if self.encoding == "ordinal":
            codes = (
                self.encoder.fit_transform(categorical)
                if fit
                else self.encoder.transform(categorical)
            )
            result = matrix.copy()
            for index, column in enumerate(CATEGORICAL_FEATURES):
                result[column] = codes[:, index]
            names = FEATURE_COLUMNS
        else:
            codes = (
                self.encoder.fit_transform(categorical)
                if fit
                else self.encoder.transform(categorical)
            )
            numeric_features = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL_FEATURES]
            numeric = matrix.loc[:, numeric_features].to_numpy(dtype=float)
            if self.scaler is not None:
                numeric = (
                    self.scaler.fit_transform(numeric)
                    if fit
                    else self.scaler.transform(numeric)
                )
            result_values = np.column_stack((codes, numeric))
            names = tuple(
                self.encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
                + numeric_features
            )
            result = pd.DataFrame(result_values, columns=names, index=matrix.index)

        result = result.astype(float)
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Encoded feature matrix contains non-finite values.")
        FeaturePipeline.validate_feature_matrix(result)
        self.feature_names_ = tuple(names)
        return result
