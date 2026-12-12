import csv
from pathlib import Path
from statistics import mean
from speeches_ideology.data import clean_text
from speeches_ideology.models import Predictor

project_directory = Path(__file__).resolve().parents[1]
model_directory = project_directory / "models" / "bert-base-c114"
predictions_file = model_directory / "validation_predictions.csv"
speeches_file = project_directory / "data" / "raw" / "speeches_114.txt"

with predictions_file.open(newline="", encoding = "utf-8") as file:
    targets = {row["speech_id"]:float(row["target"]) for row in csv.DictReader(file)}

long_speeches = []
with speeches_file.open(encoding="latin-1") as file:
    next(file)
    for line in file:
        speech_id, _, speech = line.partition("|")
        if speech_id in targets:
            full_text = clean_text(speech)
            if len(full_text.split()) >= 300:
                long_speeches.append((speech_id, full_text))

if not long_speeches:
    raise ValueError("No validation speeches >= 300 words")

full_texts = [speech for _, speech in long_speeches]
short_texts = [" ".join(text.split()[:100]) for text in full_texts]
ideology_targets = [targets[speech_id] for speech_id, _ in long_speeches]

print(f"Speeches include: {len(long_speeches):,}", flush=True)

model = Predictor(model_directory, device = "cpu")

for label, texts in [("First 100 words", short_texts), ("Full Speech", full_texts)]:
    scores = model.predict(texts)
    errors = [abs(score - target) for score, target in zip(scores, ideology_targets, strict = True)]
    print (f"{label}: MAE = {mean(errors):.3f}")