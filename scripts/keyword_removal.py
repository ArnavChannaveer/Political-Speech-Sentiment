import json
import re
import csv
from pathlib import Path
from random import Random
from statistics import mean
import torch
from speeches_ideology.models import Predictor

TERMS_PER_DIRECTION = 20
SEED = 42


def main():
    root = Path(__file__).resolve().parents[1]
    rankings_file = root / "reports" / "linguistic" / "report.json"
    model_directory = root / "models" / "bert-base-c114"
    prediction_file = model_directory / "validation_predictions.csv"
    validation_file = (root / "data" / "processed" / "congress114-voteview-refresh" / "val.jsonl")

    with rankings_file.open(encoding="utf-8") as file:
        rankings = json.load(file)["ridge"]

    terms = {entry["term"] for direction in ("negative", "positive") for entry in
             rankings[direction][:TERMS_PER_DIRECTION]}

    keyword_patterns = [re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in sorted(terms)]

    with prediction_file.open(newline="", encoding="utf-8") as file:
        targets = {row["speech_id"]: float(row["target"]) for row in csv.DictReader(file)}

    rng = Random(SEED)
    original_texts = []
    keyword_removed_texts = []
    control_text = []
    speech_targets = []
    edited_indices = []
    removed_counts = []
    skipped = 0

    with validation_file.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            speech= record["text"]
            target = targets[str(record["speech_id"])]
            matches = [match for keyword_pattern in keyword_patterns for match in keyword_pattern.finditer(speech)]
            if matches:
                word_spans = list(re.finditer(r"\S+", speech))
                keyword_positions = [index for index, word in enumerate(word_spans)
                                     if any(word.start() < match.end() and match.start() < word.end() for match in matches)]
                ordinary_position = [index for index in range(len(word_spans)) if index not in keyword_positions]
                words_to_remove = len(keyword_positions)
                if len(ordinary_position) < words_to_remove:
                    skipped +=1
                    continue

                # Remove the same number of ordinary words as keywords in this speech
                control_position = set(rng.sample(ordinary_position, words_to_remove))
                words = [word.group() for word in word_spans]
                keyword_removed_texts.append(" ".join(word for i, word in enumerate(words) if i not  in keyword_positions))
                control_text.append(" ".join(word for i, word in enumerate(words) if i not  in control_position))
                edited_indices.append(len(original_texts))
                removed_counts.append(words_to_remove)
            original_texts.append(speech)
            speech_targets.append(target)
        
        if not edited_indices:
            raise ValueError("No valid speeches for matched keyword removal")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Validation Speeches Include: {len(original_texts):,}",flush=True)
        print(f"Speeches With Words Removed: {len(edited_indices):,}",flush=True)
        print(f"Skipped(too few words for control): {skipped:,}", flush=True)
        print(f"Mean Words Removed Per Edited Speech: {mean(removed_counts):.1f}", flush=True)
        print(f"Running BERT on {device}",flush=True)

        model = Predictor(model_directory, device=device)

        print("Scoring Original Speeches", flush=True)
        original_scores = model.predict(original_texts)
        original_errors = [abs(score-target) for score, target in zip(original_scores, speech_targets, strict=True)]

        results = {"Original": original_errors}

        for label, texts in (
            ("Ridge Terms Removed", keyword_removed_texts),
            ("Ordinary Words Removed", control_text),
        ):
            print(f"Scoring {label.lower()}", flush=True)
            # Speeches with no keyword matches keep their original error in every condition
            errors = original_errors.copy()
            for index, score in zip(edited_indices, model.predict(texts), strict=True):
                errors[index] = abs(score-speech_targets[index])
            results[label] = errors
        print(f"\n{'Version':<25} {'Overall MAE':>12} {'Edited Speeches MAE':>20}")
        for label, errors, in results.items():
            edited_mae = mean(errors[index] for index in edited_indices)
            print(f"{label:<25} {mean(errors):>12.3f} {edited_mae:>20.3f}")

        keyword_errors = results["Ridge Terms Removed"]
        control_errors = results["Ordinary Words Removed"]
        edited_diff = mean(keyword_errors[index]-control_errors[index] for index in edited_indices)
        print(f"\nEdited Speeches MAE Difference (Keywords Minus Control): {edited_diff:+.3f}")

if __name__ == "__main__":
    main()


