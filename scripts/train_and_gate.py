#!/usr/bin/env python3
"""Train baseline elevator predictive-maintenance model, enforce gate, write manifest."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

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


def load_dataset(csv_path: Path, target_col: str, seed: int) -> tuple[pd.DataFrame, str]:
    if csv_path.exists():
        return pd.read_csv(csv_path), str(csv_path)
    return make_synthetic_fallback(seed=seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and gate elevator maintenance model.")
    parser.add_argument("--data", type=Path, default=Path("data/hybrid_elevator_telemetry.csv"))
    parser.add_argument("--target-col", default="target")
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--seed", type=int, default=42)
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
    df, source_label = load_dataset(args.data, args.target_col, args.seed)

    if args.target_col not in df.columns:
        print(f"ERROR: target column '{args.target_col}' not found.", file=sys.stderr)
        return 2

    drop_cols = DEFAULT_DROP_COLS | set(args.drop_cols) | {args.target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = pd.get_dummies(df[feature_cols], drop_first=True)
    y = df[args.target_col].astype(int).to_numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=args.seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    if args.shuffled_labels:
        rng = np.random.default_rng(args.seed + 999)
        y_train = rng.permutation(y_train)

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        random_state=args.seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    probs = clf.predict_proba(X_val)[:, 1] if len(clf.classes_) > 1 else np.zeros(len(y_val))

    f1 = float(f1_score(y_val, preds, zero_division=0))
    roc_auc = float(roc_auc_score(y_val, probs)) if len(np.unique(y_val)) > 1 else 0.5

    gate_passed = (f1 >= args.min_f1) and (roc_auc >= args.min_roc_auc)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts_dir / "model.joblib"
    manifest_path = args.artifacts_dir / "manifest.json"

    joblib.dump(clf, model_path)

    manifest = {
        "model_version": args.version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": source_label,
        "shuffled_labels": args.shuffled_labels,
        "excluded_columns": sorted(DEFAULT_DROP_COLS | set(args.drop_cols)),
        "feature_count": int(X.shape[1]),
        "metrics": {
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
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
