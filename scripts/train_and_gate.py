#!/usr/bin/env python3
"""Train elevator predictive-maintenance model, enforce gate, write manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DROP_COLS = {"ID", "wear_state", "reported_by"}


def make_synthetic_fallback(n_rows: int = 800, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Deterministic fallback telemetry when local/Kaggle CSVs are absent in CI."""
    rng = np.random.default_rng(seed)
    vibration = rng.normal(0.45, 0.15, n_rows).clip(0.05, 2.0)
    temp = rng.normal(62.0, 8.0, n_rows).clip(35.0, 110.0)
    current = rng.normal(14.0, 3.0, n_rows).clip(4.0, 30.0)
    door_cycles = rng.integers(100, 10000, n_rows)

    risk_score = (
        1.8 * (vibration - 0.55)
        + 0.06 * (temp - 68.0)
        + 0.08 * (current - 16.0)
        + rng.normal(0, 0.35, n_rows)
    )
    target = (risk_score > 0.0).astype(int)

    df = pd.DataFrame(
        {
            "ID": np.arange(1, n_rows + 1),
            "vibration_rms": vibration,
            "motor_temp_c": temp,
            "drive_current_a": current,
            "door_cycles": door_cycles,
            "wear_state": np.where(target == 1, "degraded", "nominal"),
            "reported_by": rng.choice(["auto", "tech_a", "tech_b"], n_rows),
            "target": target,
        }
    )
    return df, "synthetic_ci_fallback"


def load_dataset(csv_path: Path, seed: int) -> tuple[pd.DataFrame, str]:
    if csv_path.exists():
        return pd.read_csv(csv_path), str(csv_path)
    return make_synthetic_fallback(seed=seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_estimator(model_name: str, seed: int):
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=seed,
            n_jobs=2,
        )
    if model_name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        )
    if model_name == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=150,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def predict_positive_proba(estimator, X: pd.DataFrame) -> np.ndarray:
    probs = estimator.predict_proba(X)
    if probs.shape[1] == 1:
        only_class = estimator.classes_[0] if hasattr(estimator, "classes_") else 0
        return np.ones(len(X), dtype=float) if only_class == 1 else np.zeros(len(X), dtype=float)
    return probs[:, 1]


def tune_threshold_oof(model_name: str, X_train: pd.DataFrame, y_train: np.ndarray, seed: int) -> float:
    """Select F1-maximizing threshold using out-of-fold CV on X_train only."""
    unique_classes, counts = np.unique(y_train, return_counts=True)
    if len(unique_classes) < 2 or counts.min() < 3:
        return 0.5

    n_splits = min(5, int(counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_train), dtype=float)

    for train_idx, val_idx in skf.split(X_train, y_train):
        est = build_estimator(model_name, seed)
        est.fit(X_train.iloc[train_idx], y_train[train_idx])
        oof_probs[val_idx] = predict_positive_proba(est, X_train.iloc[val_idx])

    candidates = np.linspace(0.20, 0.80, 61)
    best_thresh = 0.5
    best_f1 = -1.0
    for t in candidates:
        preds = (oof_probs >= t).astype(int)
        score = float(f1_score(y_train, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(t)
    return round(best_thresh, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and gate elevator maintenance model.")
    parser.add_argument("--data", type=Path, default=Path("data/hybrid_elevator_telemetry.csv"))
    parser.add_argument("--target-col", default="target")
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model",
        choices=["rf", "logreg", "hgb"],
        default="rf",
        help="Classifier family: rf (RandomForest), logreg (scaled LogisticRegression), hgb (HistGradientBoosting).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold applied to predicted positive-class probability.",
    )
    parser.add_argument(
        "--tune-threshold-cv",
        action="store_true",
        help="Tune decision threshold via out-of-fold CV on training split only (ignores --threshold).",
    )
    parser.add_argument("--min-f1", type=float, default=0.72)
    parser.add_argument("--min-roc-auc", type=float, default=0.78)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=[],
        help="Additional leakage/identifier columns to drop beyond defaults.",
    )
    parser.add_argument(
        "--shuffled-labels",
        action="store_true",
        help="Shuffle training labels to verify the gate rejects collapsed models.",
    )
    parser.add_argument(
        "--expect-fail",
        action="store_true",
        help="Invert exit code assertion: exit 0 only if the gate rejects the model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    df, source_label = load_dataset(args.data, args.seed)

    target_col = args.target_col
    if target_col not in df.columns:
        if args.target_col == "target" and "repair_within_7d" in df.columns:
            print(
                "WARN: target column 'target' not found; falling back to 'repair_within_7d'.",
                file=sys.stderr,
            )
            target_col = "repair_within_7d"
        else:
            print(f"ERROR: target column '{args.target_col}' not found.", file=sys.stderr)
            return 2

    drop_cols = DEFAULT_DROP_COLS | set(args.drop_cols) | {args.target_col, target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = pd.get_dummies(df[feature_cols], drop_first=True)
    y = df[target_col].astype(int).to_numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=args.seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    if args.shuffled_labels:
        rng = np.random.default_rng(args.seed + 999)
        y_train = rng.permutation(y_train)

    if args.tune_threshold_cv:
        threshold = tune_threshold_oof(args.model, X_train, y_train, args.seed)
        threshold_source = "oof_cv_train_only"
    else:
        threshold = float(args.threshold)
        threshold_source = "cli_or_default"

    clf = build_estimator(args.model, args.seed)
    clf.fit(X_train, y_train)

    train_probs = predict_positive_proba(clf, X_train)
    val_probs = predict_positive_proba(clf, X_val)

    train_preds = (train_probs >= threshold).astype(int)
    val_preds = (val_probs >= threshold).astype(int)

    train_f1 = float(f1_score(y_train, train_preds, zero_division=0))
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
    precision = float(precision_score(y_val, val_preds, zero_division=0))
    recall = float(recall_score(y_val, val_preds, zero_division=0))
    roc_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_val, val_preds, labels=[0, 1]).ravel())
    train_pos_rate = float(np.mean(y_train)) if len(y_train) else 0.0
    val_pos_rate = float(np.mean(y_val)) if len(y_val) else 0.0
    train_val_f1_gap = float(train_f1 - val_f1)

    gate_passed = (val_f1 >= args.min_f1) and (roc_auc >= args.min_roc_auc)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts_dir / "model.joblib"
    manifest_path = args.artifacts_dir / "manifest.json"

    joblib.dump(clf, model_path)

    manifest = {
        "model_version": args.version,
        "model_type": args.model,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": source_label,
        "shuffled_labels": args.shuffled_labels,
        "excluded_columns": sorted(DEFAULT_DROP_COLS | set(args.drop_cols)),
        "feature_count": int(X.shape[1]),
        "threshold": threshold,
        "threshold_source": threshold_source,
        "metrics": {
            "f1": round(val_f1, 4),
            "train_f1": round(train_f1, 4),
            "train_val_f1_gap": round(train_val_f1_gap, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "roc_auc": round(roc_auc, 4),
        },
        "diagnostics": {
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "train_positive_rate": round(train_pos_rate, 4),
            "val_positive_rate": round(val_pos_rate, 4),
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            },
        },
        "thresholds": {
            "min_f1": args.min_f1,
            "min_roc_auc": args.min_roc_auc,
        },
        "gate_passed": gate_passed,
        "model_sha256": sha256_file(model_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))

    if args.expect_fail:
        if not gate_passed:
            print("OK: --expect-fail satisfied (gate blocked invalid model).")
            return 0
        print("FAIL: expected gate to reject model, but it passed.", file=sys.stderr)
        return 1

    if not gate_passed:
        print("FAIL: model did not meet evaluation gate thresholds.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
