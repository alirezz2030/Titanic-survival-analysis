"""Titanic Survival Analysis — Data Preprocessing Module.

This module provides reusable preprocessing utilities for the Titanic
survival analysis project, including missing-value handling, feature
engineering, and scikit-learn-friendly transformers.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUMERIC_FEATURES: List[str] = ["age", "fare", "sibsp", "parch"]
CATEGORICAL_FEATURES: List[str] = ["sex", "embarked", "pclass", "who", "alone"]
TARGET: str = "survived"
DROP_COLUMNS: List[str] = [
    "name",
    "ticket",
    "cabin",
    "boat",
    "body",
    "home.dest",
    "alive",  # directly duplicates the target
    "deck",   # too many missing values to be reliable
]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add family-size and traveling-alone features derived from sibsp/parch."""
    df = df.copy()
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["alone"] = df["family_size"] == 1
    return df


def add_title_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Extract title from the name column (e.g. Mr, Mrs, Miss, Master)."""
    df = df.copy()
    if "name" not in df.columns:
        return df
    df["title"] = (
        df["name"]
        .str.extract(r",\s*([^\.\s]+)\s*\.", expand=False)
        .str.strip()
    )
    # Group rare titles into a single category.
    common_titles = ["Mr", "Mrs", "Miss", "Master"]
    df["title"] = df["title"].where(df["title"].isin(common_titles), "Rare")
    return df


# ---------------------------------------------------------------------------
# scikit-learn compatible transformers
# ---------------------------------------------------------------------------

class FamilyFeatureAdder(BaseEstimator, TransformerMixin):
    """Transformer that appends family_size and alone features."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FamilyFeatureAdder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_family_features(X)


class TitleExtractor(BaseEstimator, TransformerMixin):
    """Transformer that extracts and groups title from the name column."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TitleExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_title_feature(X)


# ---------------------------------------------------------------------------
# Preprocessing pipeline builder
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(
    numeric_features: Optional[Iterable[str]] = None,
    categorical_features: Optional[Iterable[str]] = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical preprocessing.

    Numeric features are median-imputed and standard-scaled.
    Categorical features are most-frequent imputed and one-hot encoded.
    """
    numeric_features = list(numeric_features or NUMERIC_FEATURES)
    categorical_features = list(categorical_features or CATEGORICAL_FEATURES)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def split_features_target(
    df: pd.DataFrame, target: str = TARGET
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into feature matrix X and target vector y."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame.")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names: lowercase, strip, replace spaces with underscores."""
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


__all__ = [
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "TARGET",
    "DROP_COLUMNS",
    "add_family_features",
    "add_title_feature",
    "FamilyFeatureAdder",
    "TitleExtractor",
    "build_preprocessing_pipeline",
    "split_features_target",
    "clean_column_names",
]
