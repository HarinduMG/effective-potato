# Elevator Predictive Maintenance & Defensive FM Deployment

MSc Applied AI Deployment prototype (University of Moratuwa) operationalizing a governed tabular ML pipeline and a defensive Foundation Model (FM) integration on AWS.

## Overview & Proposal Summary
Facilities managers and maintenance coordinators need early visibility into elevator faults without exposing sensitive contact details or risking unsafe LLM output. Using a subsampled, windowed slice of the public Kaggle elevator predictive-maintenance dataset augmented with deterministic synthetic cabin-noise proxies and derived `repair_within_7d` labels, this project trains a tabular classifier, gates releases, and wraps FM brief generation in PII scrubbing, log sanitization, prompt-injection checks, output validation (`validate_output`), and deterministic fallback responses.

## Current Operational Status (Honest Snapshot)
- **Model Registry:** Package `v1` approved in `elevator-maintenance-models` (`ap-south-1`).
- **Endpoint / Inference:** Live `elevator-v1-endpoint` deployment is currently blocked (`endpoint-retry-failure.json`); documented fallback relies on registry/S3 artifacts rather than an active endpoint.
- **ML Pipeline Re-runs:** `scripts/train_and_gate.py` currently exits with code `2` (missing `target` column) on re-runs; prior artifacts/logs should be noted alongside this blocker.
- **FM Safety & Smoke Tests:** `GovernedFMWrapper` and `validate_output` live in `src/pii_scrubber.py` with offline unit tests in `tests/test_fm_safety_controls.py`. Branch smoke tests use `gemini-3.1-flash-lite`; `main` may still reflect drift (`fm_invocation_error`) until PRs merge.

## Attribution: Reused vs. Original Work
- **Reused / External Data:** Physical telemetry backbone from Kaggle's *Elevator Predictive Maintenance Dataset* (`predictive-maintenance-dataset.csv`, by Shivamb). See `data/DATA_PROVENANCE.md` for details, missingness notes, and proxy-label disclosures.
- **Original Code & Artifacts:**
  - `scripts/build_hybrid_data.py`: Hybrid feature engineering, synthetic noise/wear augmentation, and FM fixtures.
  - `scripts/gate_model.py` & `scripts/train_and_gate.py`: Training and registration gate scripts.
  - `src/pii_scrubber.py`: PII scrubber, log sanitizer, `GovernedFMWrapper`, and `validate_output`.
  - `tests/`: Gate checks and deterministic FM safety control tests.

## Repository Layout
```text
.
├── data/
│   ├── DATA_PROVENANCE.md
│   ├── fm_test_cases.jsonl
│   └── hybrid_elevator_telemetry.csv
├── scripts/
│   ├── build_hybrid_data.py
│   ├── gate_model.py
│   └── train_and_gate.py
├── src/
│   └── pii_scrubber.py
├── tests/
│   ├── test_fm_safety_controls.py
│   ├── test_gate.py
│   └── test_part1_gate.py
├── pytest.ini
├── README.md
└── requirements.txt
        VAL -->|pass| OUT["Governed Response<br/>used_fallback=False"]
    end

    ART -.->|context / ML prediction| IN
