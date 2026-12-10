import csv
import re
from pathlib import Path
from statistics import mean

TOPIC_TERMS = {
    "Healthcare": ("medicare", "medicaid", "health care", "healthcare", "health insurance",
                   "affordable care act","prescription drugs",),
    "Immigration": ("immigration", "immigrants", "border security", "visas", "asylum", "deportation",
                    "undocumented",),
    "Education" : ("public schools", "students", "teachers", "higher education", "education",
                   "student loans", "school funding",),
    "Taxation" : ("income tax", "tax cuts", "tax credits", "tax rates", "tax reform", "irs",),
    "Environmental Policy" : ("climate change", "clean air", "clean water", "global warming",
                    "environmental protection agency", "renewable energy", "greenhouse gas", "carbon emissions",),
}

topic_patterns = {
    topic: [
        re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in terms
    ] for topic, terms in TOPIC_TERMS.items()
}

project_directory = Path(__file__).resolve().parents[1]
predictions_file = (project_directory / "models" / "bert-base-c114" / "validation_predictions.csv")
speeches_file = project_directory / "data" / "raw" / "speeches_114.txt"

with predictions_file.open(newline="",encoding="utf-8") as file:
    predictions = {row["speech_id"]: row for row in csv.DictReader(file)}

errors_by_topic = {topic: [] for topic in (*TOPIC_TERMS, "Mixed", "Other")}
matched_ids = set()

with speeches_file.open(encoding="latin-1") as file:
    next(file)
    for line in file:
        speech_id, _, speech = line.partition("|")
        if speech_id not in predictions:
            continue

        scores = {
            topic: sum(pattern.search(speech) is not None for pattern in patterns) for
            topic, patterns in topic_patterns.items()
        }
        highest_score = max(scores.values())
        top_topics =  [topic for topic, score in scores.items() if score == highest_score]

        if highest_score == 0:
            topic = "Other"
        elif len(top_topics) > 1:
            topic = "Mixed"
        else:
            topic = top_topics[0]

        row = predictions[speech_id]
        error = abs(float(row["prediction"]) - float(row["target"]))
        errors_by_topic[topic].append(error)
        matched_ids.add(speech_id)

if matched_ids != predictions.keys():
    raise ValueError("Some predictions didn't match a speech")

print(f"{'Topic':<22} {'Speeches':>8} {'Average error':>14}")
for topic, errors in errors_by_topic.items():
    average = f"{mean(errors):.3f}" if errors else "n/a"
    print(f"{topic:22} {len(errors):>8} {average:>14}")

