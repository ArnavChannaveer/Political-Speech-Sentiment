# BERT-base Congressional speech regression

Fine-tuned `google-bert/bert-base-uncased` with a single scalar regression head.
The target is **speaker-derived Voteview `nominate_dim1`**, not independently annotated
ideological content of individual speeches. Lower/negative scores indicate more liberal
and higher/positive scores more conservative positions in modern US roll-call space.
The score is not a probability, confidence, or proof of the speech's own ideology.

## Load and predict

The weights in `best/model.safetensors` are stored with Git LFS. Install Git LFS before
cloning, or run `git lfs pull` after cloning to retrieve the actual weights. A small pointer
file alone is not a usable model. From the repository root, after installing the package:

```bash
speeches predict --model models/bert-base-c114 \
  --text "We should expand access to affordable health care."
```

No fitting or network access is required for prediction. `settings.json` records hashes
of all checkpoint files; the predictor verifies them before loading. Only local model
files are loaded, and custom remote model code is disabled.

## Training and selection

Stanford daily-edition parsed Congressional Record, Congress 114 (2015–2016), with real
Voteview legislator scores joined through exact identity matching and Bioguide IDs.
All speeches and chunks by a politician stay together: 375 train, 80 validation, 80 test
politicians after filtering, with 26,755 / 4,806 / 4,816 speeches respectively.

Token budget: at most eight 384-token chunks per speech, evenly spaced when longer.
Chunk scores are averaged before speech-level MSE. Learning rate `1e-5`, AdamW, seed 42,
one speech per microbatch, eight accumulation steps, mixed precision and gradient
checkpointing. Best checkpoint: epoch 4; stopped after epoch 6.
Selection used validation speech MAE only. No classification temperature calibration.

| Speech-level evaluation | MAE | RMSE | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|
| Validation | 0.2514 | 0.3627 | 0.6515 | 0.6264 |
| Final test | 0.2674 | 0.3696 | 0.5732 | 0.5593 |

On final-test politician-averaged predictions: MAE 0.1965, RMSE
0.2335, Pearson r 0.9042. Speeches are dependent within
politicians. These metrics concern legislator voting-derived scores, not new speech
content annotations. No confidence intervals or claims of statistical significance.
The final test has already been used for the reported evaluation.

## Limitations and provenance

Most input speeches contain at least 50 cleaned whitespace words; very short sentences
are outside that preparation criterion. OCR, upstream attribution errors, topics,
political party language, geography, and quoted material can influence predictions.
Career-level labels downloaded in 2026 can include later voting; this is retrospective,
not a prospective historical backtest. Do not infer an ordinary citizen's ideology from
this Congressional speaker-label model. Raw regression scores can fall outside [-1, 1].

Pretrained repository: https://huggingface.co/google-bert/bert-base-uncased
Pinned revision: `86b5e0934494bd15c9632b12f734a8a67f723594`.
The upstream Apache-2.0 license and model card are preserved in `LICENSE` and
`UPSTREAM-MODEL-CARD.md`. Stanford data attribution and ODC-By terms are documented in
the root README and `licenses/stanford-ODC-By-1.0.pdf`.

`settings.json`, `run_settings.json`, `history.json`, and `validation_predictions.csv`
are the original saved experiment outputs. Final-test predictions and verification are
in `runs/bert-base-c114-final-test/`. Data source hashes are in the packaged
`src/speeches_ideology/resources/sources.lock.json`.
