from pathlib import Path

import joblib
import numpy as np

from .common import empty_output, read_json, sha256, versions, write_json, write_predictions
from .data import clean_text, load_splits
from .metrics import metrics

INTERPRETATION = (
    "Predicted speaker-derived Voteview NOMINATE first dimension: lower/negative is more "
    "liberal and higher/positive more conservative in modern US congressional roll-call space. "
    "This is not an independently annotated ideology score for this speech, a probability, "
    "or a calibrated confidence. Zero does not establish neutrality."
)


def train_baseline(data_dir, output, kind="ridge", alphas=(0.1, 1.0, 10.0, 100.0), seed=42):
    """FITTING ENTRY POINT. Never called by checks, preparation, or inference."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    if kind not in ("mean", "ridge"):
        raise ValueError("kind must be mean or ridge")
    if not alphas or any(a <= 0 for a in alphas):
        raise ValueError("Ridge alpha candidates must be positive")
    splits, manifest = load_splits(data_dir)  # train and validation ONLY
    out = empty_output(output)
    train, val = splits["train"], splits["val"]
    y = np.array([r["target"] for r in train])
    settings = {
        "backend": kind,
        "seed": seed,
        "target": manifest["target"],
        "data_manifest_sha256": sha256(Path(data_dir) / "manifest.json"),
        "data_manifest": manifest,
        "versions": versions(),
        "interpretation": INTERPRETATION,
        "selection_metric": "validation speech MAE",
        "training_mean": float(y.mean()),
    }
    if kind == "mean":
        artifact = {"mean": float(y.mean())}
        scores = np.full(len(val), artifact["mean"])
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.98,
            max_features=100000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x = vectorizer.fit_transform([r["text"] for r in train])
        xv = vectorizer.transform([r["text"] for r in val])
        candidates, best = [], None
        for alpha in alphas:
            model = Ridge(alpha=alpha, solver="lsqr", random_state=seed)
            model.fit(x, y)
            p = model.predict(xv)
            report = metrics(val, p)
            candidates.append({"alpha": alpha, "validation": report})
            if best is None or report["speech"]["mae"] < best[0]:
                best = report["speech"]["mae"], model, p
        artifact = {"vectorizer": vectorizer, "regressor": best[1]}
        scores = best[2]
        settings.update(
            {
                "selected_alpha": best[1].alpha,
                "candidates": candidates,
                "vectorizer": {
                    "ngram_range": [1, 2],
                    "min_df": 3,
                    "max_df": 0.98,
                    "max_features": 100000,
                    "sublinear_tf": True,
                },
                "solver": "lsqr",
            }
        )
    joblib.dump(artifact, out / "model.joblib")
    settings["artifact_sha256"] = sha256(out / "model.joblib")
    settings["validation_metrics"] = metrics(val, scores)
    write_predictions(out / "validation_predictions.csv", val, scores)
    write_json(out / "settings.json", settings)
    return settings["validation_metrics"]


class Predictor:
    def __init__(self, model_dir, device="auto"):
        self.root = Path(model_dir)
        self.settings = read_json(self.root / "settings.json")
        self.kind = self.settings["backend"]
        if self.kind in ("mean", "ridge"):
            if sha256(self.root / "model.joblib") != self.settings["artifact_sha256"]:
                raise ValueError("Model checksum mismatch")
            self.artifact = joblib.load(self.root / "model.joblib")
        elif self.kind == "transformer":
            from .neural import NeuralPredictor

            self.neural = NeuralPredictor(self.root, self.settings, device=device)
        elif self.kind == "ensemble":
            self.members = []
            for member in self.settings["members"]:
                if sha256(Path(member["path"]) / "settings.json") != member["settings_sha256"]:
                    raise ValueError("Ensemble member has changed")
                self.members.append(Predictor(member["path"], device=device))
        else:
            raise ValueError(f"Unknown backend: {self.kind}")

    def predict(self, texts):
        texts = [clean_text(t) for t in texts]
        if not texts or any(not t for t in texts):
            raise ValueError("Provide nonempty speech text after metadata removal")
        if self.kind == "mean":
            scores = np.full(len(texts), self.artifact["mean"])
        elif self.kind == "ridge":
            scores = self.artifact["regressor"].predict(
                self.artifact["vectorizer"].transform(texts)
            )
        elif self.kind == "transformer":
            scores = self.neural.predict(texts)
        else:
            weight = self.settings["weight_first"]
            scores = weight * self.members[0].predict(texts) + (1 - weight) * self.members[
                1
            ].predict(texts)
        scores = np.asarray(scores, dtype=float)
        if not np.all(np.isfinite(scores)):
            raise ValueError("Nonfinite model output")
        return scores  # Unclipped predictions; no hidden calibration or rescaling.


def evaluate(model_dir, data_dir, output, split="val", final_test=False, device="auto"):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    if split == "test" and not final_test:
        raise ValueError("Test evaluation is locked. Explicit --final-test is required.")
    predictor = Predictor(model_dir, device=device)
    if sha256(Path(data_dir) / "manifest.json") != predictor.settings["data_manifest_sha256"]:
        raise ValueError("Evaluation data differs from the fitting manifest")
    splits, _ = load_splits(data_dir, (split,))
    out = empty_output(output)
    rows = splits[split]
    scores = predictor.predict([r["text"] for r in rows])
    report = {
        "split": split,
        "model": str(Path(model_dir).resolve()),
        "metrics": metrics(rows, scores),
        "interpretation": INTERPRETATION,
        "settings_sha256": sha256(Path(model_dir) / "settings.json"),
    }
    write_json(out / "metrics.json", report)
    write_predictions(out / "predictions.csv", rows, scores)
    return report


def select_ensemble(model_dirs, data_dir, output, device="auto"):
    """Validation-only weight selection is FITTING; owner must explicitly launch it."""
    if len(model_dirs) != 2:
        raise ValueError("Choose exactly two candidate models")
    predictors = [Predictor(p, device=device) for p in model_dirs]
    digest = sha256(Path(data_dir) / "manifest.json")
    if any(p.settings["data_manifest_sha256"] != digest for p in predictors):
        raise ValueError("All candidates must share the same data manifest")
    splits, _ = load_splits(data_dir, ("val",))
    val = splits["val"]
    scores = [p.predict([r["text"] for r in val]) for p in predictors]
    reports = []
    # Endpoints first so ties prefer a single model.
    for weight in (0.0, 1.0, 0.25, 0.5, 0.75):
        p = weight * scores[0] + (1 - weight) * scores[1]
        reports.append({"weight_first": weight, "validation": metrics(val, p)})
    best = min(reports, key=lambda r: r["validation"]["speech"]["mae"])
    out = empty_output(output)
    settings = {
        "backend": "ensemble",
        "data_manifest_sha256": digest,
        "members": [
            {"path": str(Path(p).resolve()), "settings_sha256": sha256(Path(p) / "settings.json")}
            for p in model_dirs
        ],
        "weight_first": best["weight_first"],
        "ensemble_supported": best["weight_first"] not in (0, 1),
        "candidates": reports,
        "validation_metrics": best["validation"],
        "selection_metric": "validation speech MAE",
        "versions": versions(),
        "interpretation": INTERPRETATION,
    }
    write_json(out / "settings.json", settings)
    w = best["weight_first"]
    write_predictions(out / "validation_predictions.csv", val, w * scores[0] + (1 - w) * scores[1])
    return settings
