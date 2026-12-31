# Data Provenance & Leakage Controls

## 1. Overview
This project uses a physical telemetry backbone from a public Kaggle dataset, augmented locally/in Kaggle into elevator-style telemetry windows, paired with synthetic Foundation Model (FM) evaluation fixtures. Raw and generated CSV files are excluded from Git via `.gitignore`; only provenance metadata and small synthetic test fixtures are tracked.

## 2. Source Datasets
* **Base tabular backbone:** `predictive-maintenance-dataset.csv` (Kaggle; record exact dataset URL, author/owner, license, and download date/version here).
* **Generated telemetry artifact:** `hybrid_elevator_telemetry.csv` (produced in `/kaggle/working/data/` or local working dir; **not committed**).
* **FM evaluation fixtures:** `data/fm_test_cases.jsonl` (hand-authored / synthetic prompts and expected guardrail outcomes; **committed**).

## 3. Generation & Augmentation Lineage
* **Script:** `scripts/build_hybrid_data.py`
* **Random seed:** `[e.g., 42]`
* **Windowing / augmentation:** `[e.g., rolling window size, noise/jitter assumptions, train/val/test split strategy — group by unit/session if applicable to avoid temporal leakage]`
* **Reproducibility note:** Re-run `build_hybrid_data.py` with the same seed and input file to regenerate the local CSVs; archive versioned model artifacts/manifests out-of-band in S3 rather than Git.

## 4. Target & Proxy Labels
* **Prediction target:** `[e.g., failure_within_window / maintenance_needed binary label]`
* **Proxy / synthetic label rules:** `[Document any heuristic or rule used to map base failure modes to elevator maintenance states, and note any class imbalance.]`

## 5. Leakage Controls & Excluded Columns
To prevent target leakage or shortcut learning, the following columns/fields are **excluded** from model feature matrices:
* **Identifiers:** `ID` (and any raw asset/ticket/run IDs)
* **Post-outcome / proxy leakage fields:** `wear_state` (if derived from or collinear with the target)
* **Human/reporting artifacts:** `reported_by` (and free-text notes/timestamps that leak incident handling)

*(Update this list to match the exact `DROP_COLS` / feature allowlist in `scripts/train_and_gate.py`.)*

## 6. Privacy & Safety Boundaries
* No real customer PII, building tenants, technician names, or raw production logs are stored in this repository.
* Synthetic FM test cases in `data/fm_test_cases.jsonl` exist strictly to test PII scrubbing, prompt-injection/safety handling, and fallback behavior.
