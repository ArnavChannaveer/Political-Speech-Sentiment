import csv
from pathlib import Path
from statistics import mean
from speeches_ideology.data import clean_text

project_directory = Path(__file__).resolve().parents[1]
predictions_file = (project_directory / "models" / "bert-base-c114" / "validation_predictions.csv")
speeches_file = project_directory / "data" / "raw" / "speeches_114.txt"

with predictions_file.open(newline="",encoding="utf-8") as file:
    predictions = {row["speech_id"]: row for row in csv.DictReader(file)}

errors_by_length = {"Short": [], "Medium": [], "Long" : []}
matched_ids = set()

with speeches_file.open(encoding="latin-1") as file:
    next(file)
    for line in file:
        speech_id, _, speech = line.partition("|")
        if speech_id not in predictions:
            continue

        word_count = len(clean_text(speech).split())
        if word_count < 100:
            group = "Short"
        elif word_count < 300:
            group = "Medium"
        else:
            group = "Long"

        row = predictions[speech_id]
        error = abs(float(row["prediction"]) - float(row["target"]))
        errors_by_length[group].append(error)
        matched_ids.add(speech_id)

if len(matched_ids) != len(predictions):
    raise ValueError("Some predictions didn't match a speech")

print(f"{'Length':<10} {'Speeches':>8} {'Average error':>14}")
for group, errors in errors_by_length.items():
    average = f"{mean(errors):.3f}" if errors else "n/a"
    print(f"{group:<10} {len(errors):>8} {average:>14}")