import csv

import pytest

from speeches_ideology.analysis import (
    aggregation_experiment,
    challenge_analysis,
    compare_predictions,
    error_analysis,
    read_predictions,
    word_associations,
)
from speeches_ideology.metrics import regression_metrics


def rows():
    return [
        {
            "speech_id": f"{p}-{i}",
            "politician_id": p,
            "target": target,
            "prediction": target + offset,
        }
        for p, target in (("A", -0.5), ("B", 0.5))
        for i, offset in enumerate((-0.2, 0.2))
    ]


def save(path, records):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def test_document_pmi_counts_repeated_words_once():
    report = word_associations(
        [
            {"text": "union union common", "target": -0.5},
            {"text": "market common", "target": 0.5},
        ],
        min_count=1,
    )
    words = {r["word"]: r for r in report["top_words"]["negative"]}
    assert words["union"]["pmi"] == pytest.approx(1)
    assert words["union"]["document_count"] == 1
    assert words["common"]["pmi"] == pytest.approx(0)


def test_aggregation_fixed_cohort_repeatability_and_full_mean():
    records = rows() + [{"speech_id": "C-0", "politician_id": "C", "target": 0, "prediction": 1}]
    result = aggregation_experiment(records, [1, 2], repeats=10)
    assert result == aggregation_experiment(records, [1, 2], repeats=10)
    assert result["eligible_politicians"] == 2
    assert result["excluded_politicians"] == 1
    assert result["results"][0]["metrics"]["mae"]["mean"] == pytest.approx(0.2)
    assert result["results"][1]["metrics"]["mae"]["mean"] == pytest.approx(0)
    with pytest.raises(ValueError, match="No politicians"):
        aggregation_experiment(records, [10])


def test_prediction_validation_and_paired_comparison(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    save(a, rows())
    save(b, list(reversed(rows())))
    result = compare_predictions([a, b])
    assert result["models"][0]["metrics"] == result["models"][1]["metrics"]
    changed = rows()
    changed[0]["speech_id"] = "different"
    save(b, changed)
    with pytest.raises(ValueError, match="identical"):
        compare_predictions([a, b])
    save(b, rows() + [rows()[0]])
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(b)
    changed = rows()
    changed[0]["prediction"] = float("nan")
    save(b, changed)
    with pytest.raises(ValueError, match="Nonfinite"):
        read_predictions(b)


def test_error_ranking_and_text_identity_checks():
    records = rows()
    records[0]["prediction"] = 1
    assert error_analysis(records)["largest_errors"][0]["speech_id"] == "A-0"
    with pytest.raises(ValueError, match="do not match"):
        error_analysis(records, texts={})
    assert regression_metrics([0, 1], [1, 3])["mse"] == pytest.approx(2.5)


def test_challenge_directions_are_not_gold_accuracy():
    class Predictor:
        def predict(self, texts):
            return [-0.5, 0.5, 0.1, 0.1]

    pairs = [
        {"id": "one", "original": "a", "changed": "b", "expected_direction": "increase"},
        {"id": "two", "original": "c", "changed": "d", "expected_direction": "unspecified"},
    ]
    result = challenge_analysis(pairs, Predictor())
    assert result["directional_pairs"] == result["directional_matches"] == 1
    assert result["pairs"][1]["expected_direction_matched"] is None


def test_cli_writes_report_and_refuses_overwrite(tmp_path):
    import json

    from speeches_ideology.analysis import main

    predictions = tmp_path / "predictions.csv"
    output = tmp_path / "analysis"
    save(predictions, rows())
    args = [
        "aggregate",
        "--predictions",
        str(predictions),
        "--counts",
        "1",
        "2",
        "--repeats",
        "3",
        "--output",
        str(output),
    ]
    main(args)
    report = json.loads((output / "report.json").read_text())
    assert report["eligible_politicians"] == 2
    before = (output / "report.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert (output / "report.json").read_bytes() == before
