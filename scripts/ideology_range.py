import csv
from pathlib import Path
from statistics import mean

project_directory = Path(__file__).resolve().parents[1]
predictions_file = (project_directory / "models" / "bert-base-c114" / "validation_predictions.csv")

rows_by_group = {"Strongly Left": [], "Moderately Left": [],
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

        error = abs(prediction - target)
        rows_by_group[group].append((target, prediction, error))

print(
    f"{'Group':<18} {'Speeches':>8} {'Average error':>14}"
    f"{'Mean Target':>12} {'Mean Prediction':>16} {'Closer to Zero By':>18}"
    )
for group, rows  in rows_by_group.items():
    if not rows:
        continue

    average_error = mean(error for _, _, error in rows)
    mean_target = mean(target for target,_, _ in rows)
    mean_prediction = mean(prediction for _, prediction, _ in rows)
    closer_to_zero = abs(mean_target) - abs(mean_prediction)

    print(
        f"{group:<18} {len(rows):>8} {average_error:>14.3f}"
        f"{mean_target:>+12.3f} {mean_prediction:>+16.3f} {closer_to_zero:>+18.3f}"
    )
