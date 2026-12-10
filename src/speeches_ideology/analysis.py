"""Small, explicit analysis commands. No training is performed here."""

import argparse
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import empty_output, read_json, sha256, write_json
from .data import load_splits
from .metrics import metrics, regression_metrics


def read_predictions(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Prediction file is empty")
    ids, targets = set(), {}
    for row in rows:
        sid, person = row["speech_id"], row["politician_id"]
        if not sid or not person or sid in ids:
            raise ValueError("Missing identity or duplicate speech ID")
        ids.add(sid)
        for key in ("target", "prediction"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError("Nonfinite target or prediction")
        if not -1 <= row["target"] <= 1:
            raise ValueError("Target outside [-1, 1]")
        if person in targets and targets[person] != row["target"]:
            raise ValueError("Inconsistent politician targets")
        targets[person] = row["target"]
    return rows


def word_associations(rows, min_count=10, top=30):
    """Document-presence PMI; categories are label signs, not new training labels."""
    if min_count < 1 or top < 1:
        raise ValueError("min_count and top must be positive")
    counts, groups = Counter(), Counter()
    joint = {"negative": Counter(), "positive": Counter()}
    for row in rows:
        if row["target"] == 0:
            continue
        group = "negative" if row["target"] < 0 else "positive"
        words = set(re.findall(r"\b[a-z][a-z']+\b", row["text"].lower()))
        counts.update(words)
        joint[group].update(words)
        groups[group] += 1
    if not all(groups[g] for g in joint):
        raise ValueError("PMI requires both negative and positive training targets")
    result = {}
    for group in joint:
        words = [
            {
                "word": word,
                "document_count": counts[word],
                "group_count": count,
                "pmi": math.log2(count * sum(groups.values()) / (counts[word] * groups[group])),
            }
            for word, count in joint[group].items()
            if count >= min_count
        ]
        result[group] = sorted(words, key=lambda x: (-x["pmi"], x["word"]))[:top]
    return {
        "groups": dict(groups),
        "top_words": result,
        "note": "Training speeches only; document-presence PMI in bits. Zero targets excluded. "
        "Groups use target sign. Associations are not causal explanations; frequent "
        "speakers contribute more documents. min_count applies within each group.",
    }


def linguistic_analysis(data, model=None, min_count=10, top=30):
    splits, _ = load_splits(data, ("train",))
    report = word_associations(splits["train"], min_count, top)
    report["data_manifest_sha256"] = sha256(Path(data) / "manifest.json")
    if model:
        from .models import Predictor

        predictor = Predictor(model)
        if predictor.kind != "ridge":
            raise ValueError("Coefficient analysis requires a Ridge model")
        if predictor.settings["data_manifest_sha256"] != report["data_manifest_sha256"]:
            raise ValueError("Ridge model and training data manifests differ")
        names = predictor.artifact["vectorizer"].get_feature_names_out()
        coefficients = predictor.artifact["regressor"].coef_.reshape(-1)
        features = [
            {"term": str(w), "coefficient": float(c)}
            for w, c in zip(names, coefficients, strict=True)
        ]
        report["ridge"] = {
            "negative": sorted(
                (x for x in features if x["coefficient"] < 0), key=lambda x: x["coefficient"]
            )[:top],
            "positive": sorted(
                (x for x in features if x["coefficient"] > 0), key=lambda x: -x["coefficient"]
            )[:top],
            "note": "Signed coefficients for TF-IDF features, not individual speech explanations.",
        }
    return report


def error_analysis(rows, top=30, texts=None):
    if top < 1:
        raise ValueError("top must be positive")
    ranked = []
    for row in rows:
        item = dict(
            row,
            absolute_error=abs(row["prediction"] - row["target"]),
            signed_error=row["prediction"] - row["target"],
        )
        if texts is not None:
            source = texts.get(row["speech_id"])
            if source is None or any(source[k] != row[k] for k in ("politician_id", "target")):
                raise ValueError("Predictions do not match the requested text split")
            item["text"] = source["text"]
        ranked.append(item)
    groups = {}
    # Fixed descriptive ranges, not newly annotated speech ideologies.
    for name, selected in (
        ("negative", [r for r in rows if r["target"] < -0.2]),
        ("near_zero", [r for r in rows if abs(r["target"]) <= 0.2]),
        ("positive", [r for r in rows if r["target"] > 0.2]),
    ):
        if selected:
            groups[name] = metrics(selected, [r["prediction"] for r in selected])
    return {
        "overall": metrics(rows, [r["prediction"] for r in rows]),
        "target_groups": groups,
        "largest_errors": sorted(ranked, key=lambda r: -r["absolute_error"])[:top],
        "note": "Errors concern speaker-derived labels. Review examples manually for sarcasm, "
        "mixed views, procedural language, and keyword reliance; these are not "
        "automatically inferred from residuals.",
    }


def aggregation_experiment(rows, counts=(1, 5, 10, 20), repeats=100, seed=42):
    counts = sorted(set(counts))
    if not counts or min(counts) < 1 or repeats < 1:
        raise ValueError("Speech counts and repeats must be positive")
    people = defaultdict(list)
    for row in rows:
        people[row["politician_id"]].append(row)
    # Keep the same politicians at every count so cohort changes cannot explain improvements.
    eligible = [
        sorted(people[p], key=lambda r: r["speech_id"])
        for p in sorted(people)
        if len(people[p]) >= max(counts)
    ]
    if not eligible:
        raise ValueError("No politicians have enough speeches for the largest requested count")
    rng = random.Random(seed)
    trials = {k: [] for k in counts}
    truth = [group[0]["target"] for group in eligible]
    for _ in range(repeats):
        samples = [rng.sample(group, max(counts)) for group in eligible]
        for k in counts:
            scores = [np.mean([r["prediction"] for r in sample[:k]]) for sample in samples]
            trials[k].append(regression_metrics(truth, scores))
    results = []
    for k in counts:
        summary = {}
        for metric in ("mae", "mse", "rmse", "pearson_r", "spearman_rho"):
            values = [r[metric] for r in trials[k] if r[metric] is not None]
            summary[metric] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values)) if values else None,
            }
        results.append({"speeches_per_politician": k, "metrics": summary})
    return {
        "seed": seed,
        "repeats": repeats,
        "eligible_politicians": len(eligible),
        "excluded_politicians": len(people) - len(eligible),
        "results": results,
        "all_speeches_same_cohort": regression_metrics(
            truth, [np.mean([r["prediction"] for r in group]) for group in eligible]
        ),
        "note": "Equal politician weight; same cohort across counts; nested random samples "
        "without replacement. Standard deviations describe sampling variation, "
        "not confidence intervals or training-seed uncertainty.",
    }


def challenge_analysis(pairs, predictor):
    if not pairs or len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Provide nonempty diagnostic pairs with unique IDs")
    for pair in pairs:
        if pair["expected_direction"] not in ("increase", "decrease", "unspecified"):
            raise ValueError("Unknown expected_direction")
    texts = [p[key] for p in pairs for key in ("original", "changed")]
    scores = predictor.predict(texts)
    results = []
    for i, pair in enumerate(pairs):
        before, after = float(scores[2 * i]), float(scores[2 * i + 1])
        direction = pair["expected_direction"]
        matched = (
            None
            if direction == "unspecified"
            else (after > before if direction == "increase" else after < before)
        )
        results.append(
            dict(
                pair,
                original_score=before,
                changed_score=after,
                score_change=after - before,
                expected_direction_matched=matched,
            )
        )
    judged = [r for r in results if r["expected_direction_matched"] is not None]
    return {
        "pairs": results,
        "directional_pairs": len(judged),
        "directional_matches": sum(r["expected_direction_matched"] for r in judged),
        "note": "Handwritten exploratory probes, not a validated ideology benchmark. "
        "Expected directions require team review. Short inputs differ from training "
        "speeches; no exact Voteview target or accuracy claim is assigned.",
    }


def compare_predictions(paths):
    if len(paths) < 2:
        raise ValueError("Comparison requires at least two prediction files")
    reference, reports = None, []
    for path in paths:
        rows = read_predictions(path)
        identities = {r["speech_id"]: (r["politician_id"], r["target"]) for r in rows}
        if reference is not None and identities != reference:
            raise ValueError("Models must have identical speech IDs, politicians, and targets")
        reference = identities
        reports.append(
            {
                "predictions": str(path),
                "sha256": sha256(path),
                "metrics": metrics(rows, [r["prediction"] for r in rows]),
            }
        )
    return {
        "models": reports,
        "note": "Paired comparison of the same records. Confirm all files belong to the "
        "intended split. No model selection or significance claim is made.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("linguistic")
    p.add_argument("--data", default="data/processed/congress114")
    p.add_argument("--ridge-model")
    p.add_argument("--min-count", type=int, default=10)
    p.add_argument("--top", type=int, default=30)
    p = sub.add_parser("errors")
    p.add_argument("--predictions", required=True)
    p.add_argument("--data", help="Optional prepared data to include speech text")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--top", type=int, default=30)
    p = sub.add_parser("aggregate")
    p.add_argument("--predictions", required=True)
    p.add_argument("--counts", nargs="+", type=int, default=[1, 5, 10, 20])
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("challenge")
    p.add_argument("--model", required=True)
    p.add_argument(
        "--pairs", default=str(Path(__file__).parent / "resources/diagnostic_pairs.json")
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda:0"], default="auto")
    p = sub.add_parser("compare")
    p.add_argument("--predictions", nargs="+", required=True)
    for p in sub.choices.values():
        p.add_argument("--output", required=True, help="New or empty output directory")
    args = parser.parse_args(argv)
    try:
        # Reserve output first; never silently replace a previous analysis.
        out = empty_output(args.output)
        if args.command == "linguistic":
            report = linguistic_analysis(args.data, args.ridge_model, args.min_count, args.top)
        elif args.command == "errors":
            texts = None
            if args.data:
                splits, _ = load_splits(args.data, (args.split,))
                texts = {r["speech_id"]: r for r in splits[args.split]}
            report = error_analysis(read_predictions(args.predictions), args.top, texts)
        elif args.command == "aggregate":
            report = aggregation_experiment(
                read_predictions(args.predictions), args.counts, args.repeats, args.seed
            )
        elif args.command == "challenge":
            from .models import Predictor

            report = challenge_analysis(read_json(args.pairs), Predictor(args.model, args.device))
        else:
            report = compare_predictions(args.predictions)
        report["analysis_arguments"] = vars(args)
        if args.command in ("errors", "aggregate"):
            report["predictions_sha256"] = sha256(args.predictions)
        write_json(out / "report.json", report)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Saved {out / 'report.json'}")


if __name__ == "__main__":
    main()
