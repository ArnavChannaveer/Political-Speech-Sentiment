from pathlib import Path
import joblib

project_directory = Path(__file__).resolve().parents[1]
model_file = (project_directory / "models" / "ridge-c114-voteview-refresh" / "model.joblib")

model = joblib.load(model_file)
terms = model["vectorizer"].get_feature_names_out()
coefficients = model["regressor"].coef_

ranked_terms = sorted(zip(terms, coefficients, strict=True), key=lambda pair: pair[1],)

left_terms = [(term, weight) for term, weight in ranked_terms if weight < 0][:20]
right_terms = [(term, weight) for term, weight in reversed(ranked_terms) if weight > 0][:20]

for heading, results in [
    ("Top 20 Terms Pushing Predictions Left", left_terms),
    ("Top 20 Terms Pushing Predictions Right", right_terms)
]:
    print(f"\n{heading}")
    for rank, (term, weight) in enumerate(results, start=1):
        print(f"{rank:>2}. {term:<30} {weight:+.4f}")

