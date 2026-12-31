**# Elevator Predictive Maintenance & Defensive FM Deployment

MSc Applied AI Deployment prototype (University of Moratuwa) operationalizing a governed tabular ML pipeline and a defensive Foundation Model (FM) integration on AWS.

## Overview & Proposal Summary
Facilities managers and maintenance coordinators need early visibility into elevator faults without exposing sensitive contact details or risking unsafe LLM output. Using a subsampled, windowed slice of the public Kaggle elevator predictive-maintenance dataset augmented with deterministic synthetic cabin-noise proxies and derived `repair_within_7d` labels, this project trains a tabular classifier, gates releases, and wraps FM brief generation in PII scrubbing, log sanitization, prompt-injection checks, output validation (`validate_output`), and deterministic fallback responses.

## Current Operational Status (Honest Snapshot)
- **Model Registry:** Package `v1` approved in `elevator-maintenance-models` (`ap-south-1`).
- **Endpoint / Inference:** Live `elevator-v1-endpoint` deployment is currently inactive/not found (`ValidationException`, `exit_code: 254` in `ap-south-1`); documented fallback relies on registry/S3 artifacts rather than an active endpoint.
- **ML Pipeline Re-runs:** `scripts/train_and_gate.py` now falls back to `repair_within_7d` with a stderr warning when `target` is missing (commit `3b4f8b5` on `feat/fm-output-guardrails`); local `v1.0.0` baseline and failure gates passed, while local `artifacts/` files remain gitignored and should be attached to PR/submission bundles.
- **FM Safety & Smoke Tests:** `GovernedFMWrapper` and `validate_output` live in `src/pii_scrubber.py` with offline unit tests in `tests/test_fm_safety_controls.py`. Branch smoke tests use `gemini-3.1-flash-lite`; `main` may still reflect drift (`fm_invocation_error`) until PRs merge.

## Attribution: Reused vs. Original Work
- **Reused / External Data:** Physical telemetry backbone from Kaggle's *Elevator Predictive Maintenance Dataset* (`predictive-maintenance-dataset.csv`, by Shivamb). See `data/DATA_PROVENANCE.md` for details, missingness notes, and proxy-label disclosures.
- **Original Code & Artifacts:**
  - `scripts/build_hybrid_data.py`: Hybrid feature engineering, synthetic noise/wear augmentation, and FM fixtures.
  - `scripts/gate_model.py` & `scripts/train_and_gate.py`: Training and registration gate scripts.
  - `src/pii_scrubber.py`: PII scrubber, log sanitizer, `GovernedFMWrapper`, and `validate_output`.
  - `tests/`: Gate checks and deterministic FM safety control tests.

## Inference & Rollback Runbook

### Authenticated Inference & Fallback Status
- **Live endpoint status:** No live endpoint is currently active; `aws sagemaker describe-endpoint` for `elevator-v1-endpoint` in `ap-south-1` returned `ValidationException` (`exit_code: 254`, endpoint not found).
- **Failure evidence (local/attached, gitignored):** `artifacts/endpoint-retry-failure.json` (attach manually to PR/submission bundle; not tracked in Git).
- **Fallback & local verification:** Use the SageMaker Model Registry (`elevator-maintenance-models`, `ap-south-1`, `v1`) and S3 model artifacts (`model_sha256`: `659adf61794c46bf01f300824cb3b2706be261a390b5e5c4959d9bd5ce0a8da5`) as the verified fallback. Local/attached verification artifacts in `artifacts/` (gitignored):
  - `artifacts/model.joblib`
  - `artifacts/manifest.json`
  - `artifacts/train-v1.0.0.json`
  - `artifacts/gate-shuffled-fail.json`
  - `artifacts/gate-strict-fail.log`

### Rollback Strategy & Verification
1. Re-approve `v1` in the SageMaker Model Registry (`elevator-maintenance-models`).
2. Enforce the evaluation gate (`scripts/train_and_gate.py` with `--min-f1` / `--min-roc-auc` and the `repair_within_7d` fallback warning when `target` is absent).
3. Re-run `.github/workflows/deploy-model.yml` (`deploy-model.yml`) and verify the resulting registry/deployment status and artifact checksums.

## Summary
- Patched `scripts/train_and_gate.py` (`3b4f8b5`) to fall back to `repair_within_7d` with a stderr warning when `target` is absent.
- Updated `README.md` with the current operational status and the Inference & Rollback Runbook (no active endpoint; registry/S3 fallback; `v1` re-approval, gate enforcement, and `deploy-model.yml` rollback steps).

## Attached Evidence (`artifacts/`, gitignored)
- `endpoint-retry-failure.json`
- `gate-shuffled-fail.json`
- `gate-strict-fail.log`
- `train-v1.0.0.json`
- `manifest.json` / `model.joblib` (if applicable)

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
```[cite: 3]
**# Elevator Predictive Maintenance & Defensive FM Deployment

MSc Applied AI Deployment prototype (University of Moratuwa) operationalizing a governed tabular ML pipeline and a defensive Foundation Model (FM) integration on AWS.

## Overview & Proposal Summary
Facilities managers and maintenance coordinators need early visibility into elevator faults without exposing sensitive contact details or risking unsafe LLM output. Using a subsampled, windowed slice of the public Kaggle elevator predictive-maintenance dataset augmented with deterministic synthetic cabin-noise proxies and derived `repair_within_7d` labels, this project trains a tabular classifier, gates releases, and wraps FM brief generation in PII scrubbing, log sanitization, prompt-injection checks, output validation (`validate_output`), and deterministic fallback responses.

## Current Operational Status (Honest Snapshot)
- **Model Registry:** Package `v1` approved in `elevator-maintenance-models` (`ap-south-1`).
- **Endpoint / Inference:** Live `elevator-v1-endpoint` deployment is currently inactive/not found (`ValidationException`, `exit_code: 254` in `ap-south-1`); documented fallback relies on registry/S3 artifacts rather than an active endpoint.
- **ML Pipeline Re-runs:** `scripts/train_and_gate.py` now falls back to `repair_within_7d` with a stderr warning when `target` is missing (commit `3f568c5` on `feat/fm-output-guardrails`); local `v1.0.0` baseline and failure gates passed, while local `artifacts/` files remain gitignored and should be attached to PR/submission bundles.
- **FM Safety & Smoke Tests:** `GovernedFMWrapper`, `make_gemini_invoke_fn`, and `validate_output` live in `src/pii_scrubber.py` with offline unit tests in `tests/test_fm_safety_controls.py` and `tests/test_part1_gate.py`. Branch smoke tests use `gemini-3.1-flash-lite`; `main` may still reflect drift (`fm_invocation_error`) until PRs merge.

## Attribution: Reused vs. Original Work
- **Reused / External Data:** Physical telemetry backbone from Kaggle's *Elevator Predictive Maintenance Dataset* (`predictive-maintenance-dataset.csv`, by Shivamb). See `data/DATA_PROVENANCE.md` for details, missingness notes, and proxy-label disclosures.
- **Original Code & Artifacts:**
  - `scripts/build_hybrid_data.py`: Hybrid feature engineering, synthetic noise/wear augmentation, and FM fixtures.
  - `scripts/gate_model.py` & `scripts/train_and_gate.py`: Training and registration gate scripts.
  - `src/pii_scrubber.py`: PII scrubber, log sanitizer, `GovernedFMWrapper`, `make_gemini_invoke_fn`, and `validate_output`.
  - `tests/`: Gate checks and deterministic FM safety control tests.

## Inference & Rollback Runbook

### Authenticated Inference & Fallback Status
- **Live endpoint status:** No live endpoint is currently active; `aws sagemaker describe-endpoint` for `elevator-v1-endpoint` in `ap-south-1` returned `ValidationException` (`exit_code: 254`, endpoint not found).
- **Failure evidence (local/attached, gitignored):** `artifacts/endpoint-retry-failure.json` (attach manually to PR/submission bundle; not tracked in Git).
- **Fallback & local verification:** Use the SageMaker Model Registry (`elevator-maintenance-models`, `ap-south-1`, `v1`) and S3 model artifacts (`model_sha256`: `659adf61794c46bf01f300824cb3b2706be261a390b5e5c4959d9bd5ce0a8da5`) as the verified fallback. Local/attached verification artifacts in `artifacts/` (gitignored):
  - `artifacts/model.joblib`
  - `artifacts/manifest.json`
  - `artifacts/train-v1.0.0.json`
  - `artifacts/gate-shuffled-fail.json`
  - `artifacts/gate-strict-fail.log`

### Rollback Strategy & Verification
1. Re-approve `v1` in the SageMaker Model Registry (`elevator-maintenance-models`).
2. Enforce the evaluation gate (`scripts/train_and_gate.py` with `--min-f1` / `--min-roc-auc` and the `repair_within_7d` fallback warning when `target` is absent).
3. Re-run `.github/workflows/deploy-model.yml` (`deploy-model.yml`) and verify the resulting registry/deployment status and artifact checksums.

## Summary
- Patched `scripts/train_and_gate.py` (`3f568c5`) to fall back to `repair_within_7d` with a stderr warning when `target` is absent.
- Updated `README.md` with the current operational status and the Inference & Rollback Runbook (no active endpoint; registry/S3 fallback; `v1` re-approval, gate enforcement, and `deploy-model.yml` rollback steps).

## Attached Evidence (`artifacts/`, gitignored)
- `endpoint-retry-failure.json`
- `gate-shuffled-fail.json`
- `gate-strict-fail.log`
- `train-v1.0.0.json`
- `manifest.json` / `model.joblib` (if applicable)

## Repository Layout
```text
.
├── artifacts/               # gitignored local/attached evidence
│   ├── endpoint-retry-failure.json
│   ├── gate-shuffled-fail.json
│   ├── gate-strict-fail.log
│   ├── manifest.json
│   ├── model.joblib
│   └── train-v1.0.0.json
├── data/
│   ├── DATA_PROVENANCE.md
│   ├── fm_test_cases.jsonl
│   └── hybrid_elevator_telemetry.csv
├── docs/
│   ├── architecture.mmd
│   └── TECHNICAL_DECISION_NOTE.md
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
```
