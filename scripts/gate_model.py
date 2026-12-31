import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_gate(metrics_path: Path, artifact_path: Path, min_f1: float = 0.80) -> dict:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    f1 = float(metrics["f1"])
    digest = sha256_file(artifact_path)

    manifest = {
        "artifact": str(artifact_path),
        "model_sha256": digest,
        "f1": f1,
        "min_f1": min_f1,
        "passed": f1 >= min_f1,
    }
    if not manifest["passed"]:
        raise ValueError(f"Gate failed: f1={f1:.4f} < min_f1={min_f1:.4f}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--min-f1", type=float, default=0.80)
    args = parser.parse_args()

    try:
        manifest = evaluate_gate(args.metrics, args.artifact, args.min_f1)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
