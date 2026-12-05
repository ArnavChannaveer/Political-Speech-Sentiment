import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def empty_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output must be empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_rows(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_predictions(path, rows, scores):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["speech_id", "politician_id", "target", "prediction"]
        )
        writer.writeheader()
        for row, score in zip(rows, scores, strict=True):
            writer.writerow(
                {k: row[k] for k in ("speech_id", "politician_id", "target")}
                | {"prediction": float(score)}
            )


def versions():
    out = {"python": platform.python_version()}
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    out["project_source_sha256"] = source.hexdigest()
    for name in (
        "numpy",
        "scipy",
        "scikit-learn",
        "joblib",
        "PyYAML",
        "torch",
        "transformers",
        "accelerate",
    ):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out
