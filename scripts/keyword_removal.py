import json
import re
import csv
from pathlib import Path
from random import Random
from statistics import mean
from speeches_ideology.models import Predictor

TERMS_PER_DIRECTION = 20
SAMPLE_SIZE = 30
WORDS_PER_EXCERPT = 180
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
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=lambda term:(-len(term),term)))

    keyword_pattern = re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)
    with prediction_file.open(newline="", encoding="utf-8") as file:
        targets = {row["speech_id"]: float(row["target"]) for row in csv.DictReader(file)}

    candidates = []
    with validation_file.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            speech_id = str(record["speech_id"])
            if speech_id not in targets:
                continue
            excerpt = " ".join(record["text"].split()[:WORDS_PER_EXCERPT])
            matches = list(keyword_pattern.finditer(excerpt))
            if not matches:
                continue
            word_matches = list(re.finditer(r"\S+", excerpt))
            words = [word.group() for word in word_matches]
            keyword_positions = {index for index, word in enumerate(word_matches)
                                 if any(word.start()< match.end() and match.start() < word.end()
                                        for match in matches)}
            ordinary_position = [index for index in range(len(words)) if index not  in keyword_positions]
            if len(ordinary_position) >= len(keyword_positions):
                candidates.append((speech_id,excerpt,words,keyword_positions,ordinary_position))
    
    if not candidates:    
        raise ValueError("No valid excerpts have enough words for edits")

    random = Random(SEED)
    sample = random.sample(candidates, min(SAMPLE_SIZE, len(candidates)))

    original_texts = []
    keyword_removal_texts = []
    control_text = []
    sample_targets = []
    removed_counts = []

    for speech_id, excerpt,words,keyword_positions,ordinary_position in sample:
        control_position = set(random.sample(ordinary_position,len(keyword_positions)))
        original_texts.append(excerpt)
        keyword_removal_texts.append(" ".join(word for i, word in enumerate(words) if i not in keyword_positions))
        control_text.append(" ".join(word for i, word in enumerate(words) if i not in control_position))
        sample_targets.append(targets[speech_id])
        removed_counts.append(len(keyword_positions))

    model = Predictor(model_directory, device="cpu")
    conditions =(
        ("Original", original_texts),
        ("Ridge Terms Removed", keyword_removal_texts),
        ("Ordinary Words Removed", control_text),
    )

    print(f"Excerpts: {len(sample)}")
    print(f"Average words removed per edited excerpts: {mean(removed_counts):.1f}")
    print(f"{'Version':<25}: {'MAE':>8} {'Change vs Original':>20}")

    errors = {}
    for label, texts in conditions:
        scores = model.predict(texts)
        errors[label] = mean(abs(score - target) for score, target in zip(scores, sample_targets, strict=True))
        change = errors[label] - errors["Original"]
        print(f"{label:<25} {errors[label]:>8.3f} {change:>+20.3f}")
    extra_change = errors["Ridge Terms Removed"] - errors["Ordinary Words Removed"]
    print(f"\nMAE difference (Ridge Terms Removed Minus Control) : {extra_change:+.3f}")

if __name__ == "__main__":
    main()


