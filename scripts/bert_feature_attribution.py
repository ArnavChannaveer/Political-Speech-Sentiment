import json
import re
from pathlib import Path
from random import Random
from statistics import mean

from speeches_ideology.models import Predictor

TERMS = (
    "republican", "gun", "obamacare", "regulations",
    "this administration", "fornia", "vania",
)
SPEECHES_PER_TERM = 5
WORDS_PER_EXCERPT = 180


def main():
    root = Path(__file__).resolve().parents[1]
    validation_file = (
        root / "data" / "processed" / "congress114-voteview-refresh" / "val.jsonl"
    )
    with validation_file.open(encoding="utf-8") as file:
        excerpts = [
            " ".join(json.loads(line)["text"].split()[:WORDS_PER_EXCERPT])
            for line in file
        ]

    random = Random(42)
    examples = []
    for term in TERMS:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        candidates = []
        for excerpt in excerpts:
            edited, matches = pattern.subn(" ", excerpt)
            if matches and edited.strip():
                candidates.append((excerpt, " ".join(edited.split())))
        sample = random.sample(candidates, min(SPEECHES_PER_TERM, len(candidates)))
        examples.extend((term, original, edited) for original, edited in sample)

    if not examples:
        raise ValueError("No excerpts contained any of the selected terms.")

    print(f"{'Model':<8} {'Term':<24} {'N':>3} {'Mean shift':>12} {'Mean |shift|':>14}")
    for label, folder in (
        ("BERT", "bert-base-c114"),
        ("Ridge", "ridge-c114-voteview-refresh"),
    ):
        model = Predictor(root / "models" / folder, device="cpu")
        originals = model.predict([original for _, original, _ in examples])
        edited = model.predict([text for _, _, text in examples])
        by_term = {term: [] for term in TERMS}
        for (term, _, _), before, after in zip(examples, originals, edited, strict=True):
            by_term[term].append(float(before - after))
        for term, shifts in by_term.items():
            if shifts:
                print(
                    f"{label:<8} {term:<24} {len(shifts):>3} "
                    f"{mean(shifts):>+12.3f} {mean(map(abs, shifts)):>14.3f}"
                )
            else:
                print(f"{label:<8} {term:<24} {0:>3} {'n/a':>12} {'n/a':>14}")


if __name__ == "__main__":
    main()
