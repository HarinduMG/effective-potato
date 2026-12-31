import json
import pytest
from scripts.gate_model import evaluate_gate


def test_gate_rejects_failing_model(tmp_path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"dummy-model-bytes")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"f1": 0.42}), encoding="utf-8")

    with pytest.raises(ValueError, match="Gate failed"):
        evaluate_gate(metrics, artifact, min_f1=0.80)


def test_gate_accepts_passing_model(tmp_path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"dummy-model-bytes")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"f1": 0.91}), encoding="utf-8")

    manifest = evaluate_gate(metrics, artifact, min_f1=0.80)
    assert manifest["passed"] is True
    assert len(manifest["model_sha256"]) == 64
