import csv
from pathlib import Path
from statistics import mean

project_directory = Path(__file__).resolve().parents[1]
predictions_file = (project_directory / "models" / "bert-base-c114" / "validation_predictions.csv")

errors_by_group = {"Strongly Left": [], "Moderately Left": [],
                   "Moderate" : [], "Moderately Right": [], "Strongly Right": []}

with predictions_file.open(newline="",encoding="utf-8") as file:
    for row in csv.DictReader(file):
        target = float(row["target"])
        prediction = float(row["prediction"])

        if target <= -0.5:
            group = "Strongly Left"
        elif target <= -0.25:
            group = "Moderately Left"
        elif target < 0.25:
            group = "Moderate"
        elif target < 0.5:
            group = "Moderately Right"
        else:
            group = "Strongly Right"

        errors_by_group[group].append(abs(prediction-target))

print(f"{'Group':<16} {'Speeches':>8} {'Average error':>14}")
for group, errors  in errors_by_group.items():
    print(f"{group:<16} {len(errors):>8} {mean(errors):>14}")