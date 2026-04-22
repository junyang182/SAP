from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 0
TARGET = "Infection"
FEATURE_VARS = ["Subtype", "ADL", "GCS", "NIHSS", "FIB", "Ddimer", "CRP", "UA", "TG", "Hcy"]
CAT_VARS = ["Subtype", "ADL", "GCS", "NIHSS"]
NUM_VARS = ["FIB", "Ddimer", "CRP", "UA", "TG", "Hcy"]


def build_preprocessor() -> ColumnTransformer:
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CAT_VARS),
            ("num", num_pipe, NUM_VARS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model(n_estimators: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.01,
        n_estimators=n_estimators,
        subsample=0.55,
        max_depth=3,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    )


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in [TARGET] + FEATURE_VARS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[[TARGET] + FEATURE_VARS].copy()
    out[TARGET] = pd.to_numeric(out[TARGET], errors="coerce")
    if out[TARGET].isna().any() or not set(out[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Infection must be encoded as 0/1.")
    out[TARGET] = out[TARGET].astype(int)

    for col in CAT_VARS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in NUM_VARS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def choose_best_n_estimators(
    X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, max_estimators: int
) -> int:
    preprocessor = build_preprocessor()
    X_fit_t = preprocessor.fit_transform(X_fit)
    X_val_t = preprocessor.transform(X_val)

    probe_model = build_model(max_estimators)
    probe_model.fit(X_fit_t, y_fit)

    best_n = 1
    best_loss = float("inf")
    for i, probs in enumerate(probe_model.staged_predict_proba(X_val_t), start=1):
        cur_loss = log_loss(y_val, probs[:, 1], labels=[0, 1])
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_n = i
    return best_n


def compute_metrics(model: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> Dict[str, Any]:
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "accuracy": float(accuracy_score(y, pred)),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)),
    }


def build_bundle(model: Pipeline, df: pd.DataFrame, best_n: int, metrics: Dict[str, Any]) -> Dict[str, Any]:
    category_levels: Dict[str, List[int]] = {}
    defaults: Dict[str, Any] = {}
    feature_ranges: Dict[str, Dict[str, float]] = {}

    for col in CAT_VARS:
        levels = sorted([int(v) for v in df[col].dropna().unique().tolist()])
        category_levels[col] = levels
        defaults[col] = int(df[col].mode(dropna=True).iloc[0])
    for col in NUM_VARS:
        series = pd.to_numeric(df[col], errors="coerce")
        defaults[col] = float(series.median())
        feature_ranges[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
        }

    return {
        "model_name": "SGBT risk model",
        "target_name": TARGET,
        "feature_vars": FEATURE_VARS,
        "cat_vars": CAT_VARS,
        "num_vars": NUM_VARS,
        "category_levels": category_levels,
        "defaults": defaults,
        "feature_ranges": feature_ranges,
        "best_n_estimators": int(best_n),
        "threshold": 0.5,
        "pipeline": model,
        "training_metrics": metrics,
    }


def make_sample_input(df: pd.DataFrame) -> pd.DataFrame:
    sample = df[FEATURE_VARS].copy().head(10)
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export deployment-ready SGBT model bundle.")
    parser.add_argument("--data", type=str, default="SGBT_data.csv", help="Path to training CSV file.")
    parser.add_argument(
        "--outdir", type=str, default=".", help="Output directory for model bundle, metrics, and sample input."
    )
    parser.add_argument("--max-estimators", type=int, default=1000, help="Upper bound for staged search.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data)
    df = prepare_dataframe(raw)

    X = df[FEATURE_VARS]
    y = df[TARGET]

    # outer holdout for reported internal validation metrics
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )

    # inner validation to choose n_estimators
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=RANDOM_STATE
    )

    best_n = choose_best_n_estimators(X_fit, y_fit, X_val, y_val, args.max_estimators)

    # evaluation model on development split
    eval_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_model(best_n)),
        ]
    )
    eval_pipeline.fit(X_dev, y_dev)

    metrics = {
        "development": compute_metrics(eval_pipeline, X_dev, y_dev),
        "test": compute_metrics(eval_pipeline, X_test, y_test),
        "best_n_estimators": int(best_n),
        "feature_vars": FEATURE_VARS,
    }

    # final deployment model on all available data
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_model(best_n)),
        ]
    )
    final_pipeline.fit(X, y)

    bundle = build_bundle(final_pipeline, df, best_n, metrics)

    model_path = outdir / "sgbt_model_bundle.joblib"
    metrics_path = outdir / "sgbt_training_metrics.json"
    sample_input_path = outdir / "sample_input.csv"

    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    make_sample_input(df).to_csv(sample_input_path, index=False)

    print(f"Saved model bundle to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved sample input to: {sample_input_path}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
