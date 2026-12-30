# Elevator Predictive Maintenance & Defensive FM Deployment

MSc Applied AI Deployment prototype (University of Moratuwa) operationalizing a governed tabular ML pipeline and a defensive Foundation Model (FM) integration on AWS.

## Overview & Proposal Summary
Building facilities managers and maintenance coordinators need early visibility into elevator faults without exposing sensitive contact details or risking unsafe LLM output. Using a subsampled, windowed slice of the public Kaggle elevator predictive-maintenance dataset (`revolutions`, `humidity`, `vibration`, and `x1`–`x5`) augmented with deterministic synthetic cabin-noise proxies (`noise_rms_db`, `low_freq_hum_ratio`, `door_close_spike_db`) and derived `repair_within_7d` labels, this project trains a custom tabular classifier offline, gates and approves releases before a separate deployment workflow, serves predictions behind authentication, and wraps FM brief generation in PII scrubbing, log sanitization, schema validation, guardrails, and a deterministic fallback. If the FM times out, returns malformed JSON, or is blocked by guardrails during a high-risk alert, the service still returns the authenticated ML prediction and a rule-based safety checklist.

## Attribution: Reused vs. Original Work
- **Reused / External Data:** Physical telemetry backbone from Kaggle's *Elevator Predictive Maintenance Dataset* (`predictive-maintenance-dataset.csv`, by Shivamb). See `DATA_PROVENANCE.md` for details, missingness notes, and proxy-label disclosures.
- **Original Code & Artifacts:**
  - `scripts/build_hybrid_data.py`: Hybrid feature engineering, synthetic noise/wear augmentation, and fabricated FM test fixtures.
  - `scripts/` & `src/`: Training/gate runner, `reported_by` stripping, PII scrubber, log sanitizer, FM wrapper, schema/guardrail checks, and fallback logic.
  - `.github/workflows/`: Separate ML train/gate workflow and approved-release deployment workflow.
  - `docs/`: Architecture diagram and 1-page Technical Decision Note.

## Repository Layout
```text
.
├── .github/workflows/
│   ├── ml-train-gate.yml          # Offline/CI training, gate check, failed-gate test, manifest
│   └── deploy-inference.yml       # Separate CD triggered only on approved model versions
├── data/
│   ├── fm_test_cases.jsonl        # Small synthetic FM + fabricated-PII fixtures
│   └── DATA_PROVENANCE.md         # Source attribution, seed, leakage exclusions, PII policy
├── docs/
│   ├── architecture.*             # System & trust-boundary diagram
│   └── technical-decision-note.*  # 1-page decision note
├── scripts/
│   ├── build_hybrid_data.py       # Generates hybrid telemetry & FM test fixtures
│   └── train_and_gate.py          # Trains classifier, enforces gate, runs shuffled-label check
├── src/
│   ├── inference_api.py           # Auth inference entrypoint; strips reported_by for ML
│   ├── pii_scrubber.py            # Pre-FM redaction + log sanitizer
│   └── fm_wrapper.py              # FM call, JSON schema validation, guardrails, fallback
├── tests/
│   └── test_pii_and_guardrails.py # Unit tests for redaction, log masking, and fallback
├── .env.example                   # Non-secret config template
├── .gitignore
└── requirements.txt
