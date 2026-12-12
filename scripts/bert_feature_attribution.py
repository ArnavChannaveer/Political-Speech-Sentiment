import json
import re
from pathlib import Path
from statistics import mean
import torch
from speeches_ideology.models import Predictor

TERMS_PER_DIRECTION = 20

def main():
    root = Path(__file__).resolve().parents[1]
    rankings_file = root / "reports" / "linguistic" / "report.json"
    with rankings_file.open(encoding = "utf-8") as file:
        rankings = json.load(file)["ridge"]
    terms = [entry["term"] for direction in ("negative", "positive") for entry in
             rankings[direction][:TERMS_PER_DIRECTION]
             ]
    validation_file = (root/"data"/"processed"/"congress114-voteview-refresh"/"val.jsonl")
    with validation_file.open(encoding="utf-8") as file:
        speeches = [json.loads(line)["text"] for line in file]
    examples = []
    for term in terms:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        for speech in speeches:
            edited, matches = pattern.subn(" ", speech)
            if matches and edited.strip():
                examples.append((term, speech, " ".join(edited.split())))

    if not examples:
        raise ValueError("No valid speeches contained any of the selected terms")

    print(f"Term-Speech Comparisons: {len(examples):,}", flush=True)
    print(f"BERT Prediction: {2*len(examples):,}",flush=True)

    bert_device = "cuda" if torch.cuda.is_available() else "cpu"
    original_speeches = [original for _, original,_ in examples]
    edited_speeches = [edited for _,_,edited  in examples]



    print(f"{'Model':<8} {'Term':<24} {'N':>3} {'Mean Shift':>12} {'Mean |Shift|':>14}")


    for label, folder, device in (
        ("BERT", "bert-base-c114", bert_device),
        ("Ridge", "ridge-c114-voteview-refresh", "cpu"),
        ):
        print(f"\nRunning {label} on {device}",flush=True)
        model = Predictor(root / "models" / folder, device=device)
        original_scores = model.predict(original_speeches)
        edited_scores = model.predict(edited_speeches)
        by_term = {term: [] for term in terms}
        for (term, _, _), before, after in zip(examples, original_scores, edited_scores, strict=True):
            # Positive shift means removal lowered the predicted score (moved it left)
            by_term[term].append(float(before-after))
        for term, shifts in by_term.items():
            if shifts:
                print(
                    f"{label:<8} {term:<24} {len(shifts):>3}"
                    f"{mean(shifts):>12.3f} {mean(map(abs, shifts)):>14.3f}"
                )
            else:
                print(f"{label:<8} {term:<24} {0:>3} {'n/a':>14}")

if __name__ == "__main__":
    main()