from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

ID_COLUMN = "Transaction_ID"
TARGET_COLUMN = "Is_Fraud"
CATEGORICAL_FEATURES = (
    "City",
    "Payment_Method",
    "Merchant_Category",
    "Device_Type",
)
NUMERIC_FEATURES = (
    "Hour_of_Day",
    "Amount_IQD",
    "Distance_From_Home_km",
    "Tx_Count_Last_1H",
    "Account_Age_Days",
    "Is_Foreign_IP",
)
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

_CATEGORY_ALIASES = {
    "baghdad": "Baghdad",
    "بغداد": "Baghdad",
    "basra": "Basra",
    "البصرة": "Basra",
    "erbil": "Erbil",
    "أربيل": "Erbil",
    "اربيل": "Erbil",
    "najaf": "Najaf",
    "النجف": "Najaf",
    "karbala": "Karbala",
    "كربلاء": "Karbala",
    "nineveh": "Nineveh",
    "نينوى": "Nineveh",
    "sulaymaniyah": "Sulaymaniyah",
    "السليمانية": "Sulaymaniyah",
    "mastercard_rafidain": "MasterCard_Rafidain",
    "master_card_rafidain": "MasterCard_Rafidain",
    "qicard": "QiCard",
    "qi_card": "QiCard",
    "zaincash": "ZainCash",
    "zain_cash": "ZainCash",
    "asiahawala": "AsiaHawala",
    "asia_hawala": "AsiaHawala",
    "fib_card": "FIB_Card",
    "fibcard": "FIB_Card",
    "ios": "iOS",
    "android": "Android",
    "pos_terminal": "POS_Terminal",
    "web_browser": "Web_Browser",
}

_VALID_RANGES = {
    "Hour_of_Day": (0, 23),
    "Amount_IQD": (0, None),
    "Distance_From_Home_km": (0, None),
    "Tx_Count_Last_1H": (0, None),
    "Account_Age_Days": (0, None),
    "Is_Foreign_IP": (0, 1),
}


def _normalize_category(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    normalized = "_".join(str(value).strip().lower().replace("-", " ").split())
    return _CATEGORY_ALIASES.get(normalized, normalized)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize categories and mark missing or invalid values for pipeline imputation."""
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing)}")

    features = data.loc[:, FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].map(_normalize_category)

    for column, (minimum, maximum) in _VALID_RANGES.items():
        values = pd.to_numeric(features[column], errors="coerce")
        invalid = values.isna()
        if minimum is not None:
            invalid |= values < minimum
        if maximum is not None:
            invalid |= values > maximum
        features[column] = values.mask(invalid)
    return features


class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, values: np.ndarray, y: Any = None) -> IQRClipper:
        quartiles = np.nanpercentile(values, [25, 75], axis=0)
        spread = quartiles[1] - quartiles[0]
        self.lower_bounds_ = quartiles[0] - 1.5 * spread
        self.upper_bounds_ = quartiles[1] + 1.5 * spread
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)


def count_iqr_outliers(data: pd.DataFrame) -> int:
    features = prepare_features(data)
    count = 0
    for column in NUMERIC_FEATURES:
        values = features[column].dropna()
        if values.empty:
            continue
        lower = values.quantile(0.25)
        upper = values.quantile(0.75)
        spread = upper - lower
        count += int(((values < lower - 1.5 * spread) | (values > upper + 1.5 * spread)).sum())
    return count


def _make_pipeline(classifier: Any) -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_clipper", IQRClipper()),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def _candidate_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": _make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        ),
        "Random Forest": _make_pipeline(
            RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )
        ),
    }


def train_model(
    training_csv: str | Path,
    model_path: str | Path,
    metrics_path: str | Path,
) -> dict[str, Any]:
    data = pd.read_csv(training_csv)
    missing = [column for column in [ID_COLUMN, TARGET_COLUMN, *FEATURES] if column not in data]
    if missing:
        raise ValueError(f"Training CSV is missing columns: {', '.join(missing)}")

    labels = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError(f"{TARGET_COLUMN} must contain both binary labels 0 and 1.")

    features = prepare_features(data)
    train_x, valid_x, train_y, valid_y = train_test_split(
        features,
        labels.astype(int),
        test_size=0.25,
        stratify=labels.astype(int),
        random_state=42,
    )

    evaluations: dict[str, dict[str, Any]] = {}
    for name, pipeline in _candidate_models().items():
        pipeline.fit(train_x, train_y)
        predicted = pipeline.predict(valid_x)
        probabilities = pipeline.predict_proba(valid_x)[:, 1]
        evaluations[name] = {
            "precision": float(precision_score(valid_y, predicted, zero_division=0)),
            "recall": float(recall_score(valid_y, predicted, zero_division=0)),
            "f1": float(f1_score(valid_y, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(valid_y, predicted)),
            "roc_auc": float(roc_auc_score(valid_y, probabilities)),
            "confusion_matrix": confusion_matrix(valid_y, predicted).tolist(),
        }

    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cross_validation_evaluations: dict[str, dict[str, Any]] = {}
    for name, pipeline in _candidate_models().items():
        probabilities = cross_val_predict(
            pipeline,
            features,
            labels.astype(int),
            cv=cross_validation,
            method="predict_proba",
        )[:, 1]
        predicted = (probabilities >= 0.5).astype(int)
        cross_validation_evaluations[name] = {
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probabilities)),
            "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
        }

    selected_name = max(
        cross_validation_evaluations,
        key=lambda name: (
            cross_validation_evaluations[name]["f1"],
            cross_validation_evaluations[name]["recall"],
            cross_validation_evaluations[name]["precision"],
        ),
    )
    final_model = _candidate_models()[selected_name]
    final_model.fit(features, labels.astype(int))

    metrics = {
        "selected_model": selected_name,
        "threshold": 0.5,
        "training_rows": int(len(data)),
        "fraud_rows": int(labels.sum()),
        "validation_rows": int(len(valid_y)),
        "validation_metrics": evaluations,
        "cross_validation_folds": 5,
        "cross_validation_metrics": cross_validation_evaluations,
        "selection_metric": "5-fold cross-validation F1-score, with Recall as the tie-breaker",
    }
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": final_model, "model_name": selected_name, "threshold": 0.5, "metrics": metrics},
        model_path,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_model(model_path: str | Path) -> dict[str, Any]:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run train.py first.")
    return joblib.load(model_path)


def predict_transactions(
    data: pd.DataFrame,
    bundle: dict[str, Any],
    threshold: float | None = None,
) -> pd.DataFrame:
    features = prepare_features(data)
    probabilities = bundle["model"].predict_proba(features)[:, 1]
    decision_threshold = bundle.get("threshold", 0.5) if threshold is None else threshold
    predictions = (probabilities >= decision_threshold).astype(int)
    result = pd.DataFrame(
        {
            ID_COLUMN: data[ID_COLUMN].values if ID_COLUMN in data else data.index.astype(str),
            TARGET_COLUMN: predictions,
            "Fraud_Probability": probabilities,
        }
    )
    return result


def create_submission(
    test_csv: str | Path,
    bundle: dict[str, Any],
    output_csv: str | Path,
    threshold: float | None = None,
) -> pd.DataFrame:
    test_data = pd.read_csv(test_csv)
    if ID_COLUMN not in test_data:
        raise ValueError(f"Test CSV must contain {ID_COLUMN}.")
    predictions = predict_transactions(test_data, bundle, threshold)
    submission = predictions.loc[:, [ID_COLUMN, TARGET_COLUMN]]
    submission.to_csv(output_csv, index=False)
    return submission
