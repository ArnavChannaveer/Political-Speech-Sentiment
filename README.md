# Speech text → speaker-derived ideology

A Python regression project for predicting speaker-derived ideology from Congressional
speech text.

**Ready now:** an independent `.venv`, the published 114th Congress inputs, checked
politician-disjoint splits, and pinned pretrained DistilRoBERTa weights are present.
The owner has launched mean, Ridge, and DistilRoBERTa fitting runs; their saved validation
results are in `reports/validation-review.json`. A BERT-base comparison is prepared below.
**You launch all fitting commands.** Setup and verification perform no fitting. BERT-base's
final test has now been evaluated with explicit owner authorization; results are in
`runs/bert-base-c114-final-test/`. DistilRoBERTa has not been evaluated on the final test.

## Use the saved BERT model from GitHub

This repository includes the fine-tuned BERT checkpoint, tokenizer, experiment settings,
and final-test predictions. The large weights use **Git LFS**. Install
[Git LFS](https://git-lfs.com/) before cloning:

```bash
git lfs install
git clone --branch codex/initial-project \
  https://github.com/ArnavChannaveer/Political-Speech-Sentiment.git
cd Political-Speech-Sentiment
git lfs pull
```

Create a Python environment and install the dependencies as described below. Then run:

```bash
speeches predict --model models/bert-base-c114 \
  --text "We should expand access to affordable health care."
```

Prediction with the saved checkpoint needs no training, raw dataset, or pretrained
download. The [BERT model card](models/bert-base-c114/README.md) describes its target,
limitations, and validation/final-test results. Other trained models, local environments,
raw data, and pretrained downloads remain excluded from Git. The preparation commands
below reproduce the published inputs for owner-launched experiments.

## What is being predicted

The target is Voteview's **`nominate_dim1` for the speech's legislator**. It estimates a
legislator's first-dimensional position from roll-call voting, commonly interpreted as
economic liberalism–conservatism. In modern US Congresses, lower/negative scores indicate
more liberal positions and higher/positive scores more conservative positions. The label
range is [-1, 1]; raw regression predictions are deliberately not clipped and may exceed it.

Every retained speech by the same politician receives that politician's score. These are
**speaker-derived labels, not independently annotated ideological content of speeches**.
No continuous label is invented from party. Party is used only as a join consistency check
and retained as metadata; it is never supplied as a model feature.

NOMINATE assumes a static career position; Voteview's Nokken–Poole estimates instead treat
Congresses separately. We choose the documented first NOMINATE dimension as a clearly
defined initial target, not a statement-level or comprehensive ideology measure. This
download is a retrospective snapshot: career estimates can incorporate voting after
2015–2016 and can change with later Voteview updates. This is not a prospective backtest.
See [Voteview's member documentation](https://voteview.com/articles/data_help_members).

A near-zero prediction does not establish neutrality or uncertainty. A score is neither
a probability nor calibrated confidence. Topic, geography, party language, speechwriters,
quoted material, and procedure can all proxy the speaker's voting position. Politician
holdout tests generalization to unseen politicians in this Congress, not unseen eras,
ordinary citizens, or independent beliefs expressed in arbitrary statements. OCR and
upstream attribution errors remain possible despite automated integrity checks.

## Open in VS Code

Open **this folder** as the workspace. Select `.venv/bin/python` as the Python interpreter.
The terminal commands assume Bash on this Linux machine:

```bash
cd "/home/user/Documents/ChatGPT/Political Sentiment/speeches-ideology"
source .venv/bin/activate
speeches --help
```

VS Code's **Terminal → Run Task** offers non-training tests, prepared-data checks, and a
GPU inference preflight. No task automatically starts fitting. `python -m speeches_ideology`
is equivalent to `speeches`.

## Data and automatic checks

Use the **114th Congress (2015–2016), daily edition**, from
[Stanford's parsed Congressional Record](https://data.stanford.edu/congress_text).
The downloader retrieves only speeches, descriptions, and SpeakerMap ZIP members using
HTTP ranges (about 45 MB compressed), instead of the entire 2.8 GB archive. It checks ZIP
CRCs, saves SHA-256 digests and download provenance, and retains the Stanford codebook and
ODC-By license. Speech bytes are read as Latin-1; literal pipes inside text are preserved.

Stanford `speakerid` is **not ICPSR**. Identity resolution uses exact normalized first/last
names, gender, state, chamber, and district against the pinned congress-legislators commit
cited by Stanford's codebook, then joins to Voteview on **Bioguide ID + chamber + Congress**.
Accent/case/punctuation normalization is deterministic; there is no fuzzy matching,
handwritten identity exception list, manual audit, or new annotation. Date/service, state,
party, district, and cardinality checks provide independent constraints. The documented
at-large district coding difference (0 versus 1) is allowed explicitly.

The prepared snapshot has:

| Stage | Count |
|---|---:|
| Parsed speeches | 112,290 |
| Speeches with upstream Stanford speaker mappings | 67,971 |
| Voting speaker profiles matched uniquely to Voteview | 537 / 537 |
| Mapped speeches with a real Voteview label | 67,642 |
| Nonvoting delegate speeches excluded | 329 |
| Speech/map chamber disagreements excluded | 44 |
| Speeches under 50 cleaned whitespace words excluded | 31,145 |
| Repeated text within a politician removed | 46 |
| Text shared across politicians: all copies removed | 30 |
| Final retained speeches | 36,377 |

The 44,319 speeches without an upstream mapping are excluded rather than assigned a
guessed speaker. The 100% join coverage describes **already mapped voting speakers**,
not all parsed speeches and not independently verified attribution accuracy.

Preparation fails on malformed metadata, duplicate raw keys, inconsistent speaker profiles,
ambiguous Voteview identities, source disagreements, or invalid scores. Individual records
with conflicting chamber/date/service/length metadata are excluded and logged. Preparation
stops if voting-speaker identity coverage drops below 99%, or if inconsistent records exceed
1% of labelled speeches. Output reports contain every rejected identity and inconsistent ID.

Speaker headers are already separated by Stanford; cleaning strips any remaining known
leading demarcation, explicit metadata lines, and compact party/state tags. **Only the
`text` field enters either model**. Party references within substantive speech remain.
This removes explicit supplied metadata, not every possible identity or party clue in prose.

Normalized exact duplicate text is handled **before splitting**. Cross-politician shared
text is removed entirely; repeats by one politician keep their earliest speech ID.
This is not near-duplicate detection: related debates and paraphrases can remain.

The split shuffles **Bioguide politician IDs**, seed 42, into 70%/15%/15%. It does not
stratify or tune against test labels. Splitting precedes tokenization and chunking:

| Split | Politicians | Speeches |
|---|---:|---:|
| Train | 375 | 26,755 |
| Validation | 80 | 4,806 |
| Test | 80 | 4,816 |

Every speech and chunk from a politician stays in the same split, including possible
multiple Stanford IDs. Checks reject missing/nonfinite labels, inconsistent within-person
labels, duplicate speech IDs, and normalized text or politician overlap. Data checks may
read test records for integrity; **they never generate test predictions or performance**.

```bash
# Existing files are verified, not fetched or overwritten unnecessarily.
speeches download
speeches download-model
speeches check-data
speeches preflight --require-cuda
python -m pytest -q

# Reproduce preparation into a NEW directory; this is not model fitting.
speeches prepare --raw data/raw --output data/processed/congress114-reproduced \
  --seed 42 --min-words 50
```

Raw hashes are pinned in the packaged `resources/sources.lock.json`. If a published file
changes, downloading fails rather than silently changing labels. Preserve `data/raw` for
exact reproduction; a newer source snapshot requires a deliberate new experiment/lock.
Pretrained model revision is pinned to `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`.

## Launch fitting yourself

All output model/evaluation directories must be new or empty. Commands never overwrite
an existing experiment. Training functions load **train and validation only**, never the
test split. There are no automatic training or calibration hooks in setup or tests.

```bash
# These commands FIT models. Run them only when ready.
speeches train-baseline --kind mean --output models/mean-c114
speeches train-baseline --kind ridge --output models/ridge-c114 \
  --alphas 0.1 1 10 100 --seed 42

# Full transformer command is in this script. Extra flags override its defaults.
bash scripts/train_transformer.sh
# Example alternative experiment:
bash scripts/train_transformer.sh --output models/distilroberta-c114-lr2e5 \
  --learning-rate 2e-5 --seed 42
```

The **training-mean baseline** uses the speech-weighted mean of training targets.
Its constant predictions have undefined correlation, saved as JSON `null` rather than zero.
**TF-IDF + Ridge** learns word unigram/bigram vocabulary and IDF on training speeches only,
then selects alpha by validation speech MAE. Settings include all alpha candidates,
vocabulary limits, solver, seeds, and validation results.

The transformer is **[DistilRoBERTa-base](https://huggingface.co/distilbert/distilroberta-base)**,
a general English encoder, adapted for speeches with deterministic token chunks. It was
not pretrained specifically on Congressional speeches. Its compact size
is a practical starting point for the RTX 4070 Super; superiority over Ridge is unproven.

Each chunk has at most 384 tokens including special tokens. Up to eight nonoverlapping
chunks are used per speech. Longer speeches use evenly spaced chunks covering the beginning,
middle, and end, with actual coverage saved in settings. This caps GPU memory and discards
some content in very long speeches; increase `--max-chunks` only if memory permits. TF-IDF
sees the full cleaned speech, so document the different text budgets when comparing models.

A shared **scalar regression head** produces chunk scores, averaged into a speech score.
Training minimizes MSE of that speech average against the speaker-derived target, so long
speeches do not contribute extra loss merely because they contain more chunks. There is
no cross-chunk attention. Inference uses exactly the same chunk selection and aggregation.

Defaults: LR `1e-5`, AdamW, weight decay 0.01, up to 10 epochs, one speech per microbatch,
eight accumulation steps, gradient norm clipping 1.0, CUDA mixed precision, and seed 42.
Validation runs each epoch. **Best validation speech MAE** selects `best/`; early stopping
uses patience 2 and configurable `--min-delta` (default 0). Prediction always reloads the
best checkpoint. All these options are exposed by `speeches train-transformer --help`.
If memory is tight, lower `--max-chunks` or `--max-length`; batch size counts speeches,
each of which can create several chunk sequences. Training has not been memory-benchmarked.

Python/NumPy/PyTorch seeds, shuffle state, cuDNN behavior, and deterministic PyTorch algorithms
are configured. The script sets `CUBLAS_WORKSPACE_CONFIG`. Determinism is intended for the
same software/hardware environment; identical results across versions are not guaranteed.

There is **no class weighting, label smoothing, classification temperature scaling, or
classification head with left/center/right categories**. Continuous targets require
regression, and the code does not infer categories from party.

## BERT-base comparison

The additional backbone is
[google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased), pinned
to revision `86b5e0934494bd15c9632b12f734a8a67f723594`. It uses the same scalar regression
task, data manifest, politician splits, and speech-level chunk aggregation.

The independent pretrained weights are downloaded to `pretrained/bert-base-uncased`.
Model downloads check both repository/revision identity and checksums, so a BERT request
cannot silently reuse the DistilRoBERTa download directory.

From Fish or Bash, these commands work without activating a virtual environment:

```bash
cd "/home/user/Documents/ChatGPT/Political Sentiment/speeches-ideology"

# Download or verify weights; no fitting.
.venv/bin/speeches download-model --model bert-base-uncased

# Optional GPU encoder inference only; no regression fitting or evaluation.
.venv/bin/speeches preflight --base-model pretrained/bert-base-uncased \
  --require-cuda --output reports/bert-preflight.json

# FITTING: launch this yourself when ready.
bash scripts/train_bert.sh
```

The new output is `models/bert-base-c114`. Existing models are preserved; to rerun, choose
a new directory with `bash scripts/train_bert.sh --output models/bert-base-c114-run2`.

Comparison settings match the completed DistilRoBERTa run: seed 42, LR `1e-5`, maximum 10
epochs, batch size one speech, eight accumulation steps, maximum eight 384-token chunks,
MSE loss, best validation speech MAE, and early-stopping patience two. BERT additionally
enables `--gradient-checkpointing`, recomputing activations during backward to save memory.
It does not change the target, loss definition, or text budget. No backward/optimizer
verification or BERT training has been performed by setup; training memory remains untested.

BERT lowercases text and uses WordPiece tokenization; DistilRoBERTa uses a different
tokenizer. Equal maximum token/chunk counts therefore do not mean exactly equal words
seen. Actual token coverage is recorded separately in each model's settings. This compares
the complete pretrained backbones and tokenizers, rather than isolating architecture alone.

After the owner finishes fitting, inspect its saved `settings.json`, `history.json`, and
`validation_predictions.csv`. The usual prediction command then works:

```bash
.venv/bin/speeches predict --model models/bert-base-c114 \
  --text "We should expand access to affordable health care."
```

Continue to select models using validation results. Final-test evaluation stays behind
the separate explicit `--final-test` gate.

## Validation, optional ensemble, and final-test gate

Each fitting command saves validation metrics and per-speech predictions. To re-evaluate
validation after fitting:

```bash
speeches evaluate --model models/ridge-c114 --split val --output runs/ridge-c114-val
speeches evaluate --model models/distilroberta-c114 --split val \
  --output runs/distilroberta-c114-val

# This is FITTING a blend weight. Launch manually, only after both candidates exist.
speeches select-ensemble --models models/ridge-c114 models/distilroberta-c114 \
  --output models/blend-c114
```

The optional selector compares weights 0, 0.25, 0.5, 0.75, 1 on validation speech MAE.
It keeps a blend only if it strictly improves on both single models; ties favor a single
model. `ensemble_supported` records the result. This reuses the validation set and can
overfit selection; it provides no independent evidence of generalization. No ensemble
has been selected yet. Ensemble artifacts reference both original model directories;
preserve them and their checksums alongside the blend.

Evaluation exports **MAE, MSE, RMSE, Pearson r, and Spearman rho**, both across speeches and
after averaging predictions per held-out politician. The second view gives politicians
equal weight; it does not validate speech-level ideology annotations. There are no
uncertainty intervals, and speeches by one politician are dependent observations.

`evaluate` defaults to validation. `--split test` refuses to proceed without `--final-test`.
Do not unlock it until model/settings/selection decisions are frozen and you explicitly
authorize final evaluation. The eventual command (not run during setup) is:

```bash
speeches evaluate --model models/CHOSEN-FROZEN-MODEL --split test --final-test \
  --output runs/final-test
```

## Predict after fitting

```bash
speeches predict --model models/ridge-c114 \
  --text "We should expand access to affordable health care."
speeches predict --model models/distilroberta-c114 --file /absolute/path/to/speech.txt
speeches predict --model models/blend-c114 --jsonl /absolute/path/to/speeches.jsonl \
  --output runs/new-speech-predictions.json
```

`--file` is one complete UTF-8 speech, preserving paragraphs. Batch JSONL contains one
object per speech, e.g. `{"id":"example-1","text":"Full speech here."}`. Results include
the numerical score, its speaker-derived interpretation, and a flag for predictions
outside [-1, 1]. No pretrained-only ideology prediction is offered: the downloaded
backbone has not learned this target. Only load trusted local model artifacts (the Ridge
artifact uses joblib).

## Hardware, reproduction, and artifacts

The project environment uses **PyTorch 2.11.0+cu128 / CUDA 12.8**. The setup confirmed
an actual CUDA matrix operation and
pretrained encoder forward pass on **NVIDIA GeForce RTX 4070 SUPER**, 11.62 GiB, with no
driver changes. See `reports/preflight.json`. That check uses inference only: it does
not establish full training speed or memory requirements. A restricted sandbox reports
CUDA unavailable even though the normal host process works; use your normal VS Code
terminal with `--require-cuda` to prevent silent CPU fallback.

For a clean independent install on this Linux NVIDIA machine (existing setup needs none):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r requirements-lock.txt
python -m pip install --no-deps -e .
speeches download
speeches download-model
speeches prepare --output data/processed/congress114
```

The lock records the complete installed environment. For a different platform, install
`.[dev,transformer]` and a platform-appropriate PyTorch build instead. On this machine,
`requirements-cuda.txt` records the already tested build; no driver change is suggested.

Artifacts:

- `data/raw/sources.json`: URLs, retrieval time, hashes, archive identity/CRCs, license.
- `data/processed/congress114/`: split JSONL, manifest, speaker crosswalk, join report.
- `pretrained/distilroberta-base/source.json`: upstream commit and weight/tokenizer hashes.
- `models/<experiment>/`: settings, validation metrics, per-speech predictions, fitted model;
  transformer runs also save epoch history, token coverage, and best checkpoint.
- `runs/<evaluation>/`: immutable output directory with metrics and per-speech predictions.
- `reports/`: checked data counts, source/method investigation, and inference verification.

## Attribution

Gentzkow, Matthew, Jesse M. Shapiro, and Matt Taddy. *Congressional Record for the
43rd–114th Congresses: Parsed Speeches and Phrase Counts*. Stanford Libraries, 2018.
[Dataset and ODC-By 1.0 terms](https://data.stanford.edu/congress_text). Preserve attribution,
license, and original notices with redistribution or public use of derived works.

Lewis, Jeffrey B., Keith Poole, Howard Rosenthal, Adam Boche, Aaron Rudkin, and Luke Sonnet.
*Voteview: Congressional Roll-Call Votes Database* (2026). [Voteview](https://voteview.com/).

Identity bridge: [unitedstates/congress-legislators, pinned snapshot](https://github.com/unitedstates/congress-legislators/tree/1473ea983d5538c25f5d315626445ab038d8141b).
Architecture/model documentation: [DistilRoBERTa](https://huggingface.co/distilbert/distilroberta-base)
and [RoBERTa regression interface](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/roberta).

## Proposal analyses

These commands use ordinary Python and the existing data/model readers. They never fit a
model. Each `--output` must be a new or empty directory. Run from the repository root with
the package installed. Prefer validation results while developing analyses; the BERT test
set has already been evaluated, so do not use its results to tune models or probe choices.

```bash
# Training-only word associations; omit --ridge-model if that artifact is unavailable.
python -m speeches_ideology.analysis linguistic \
  --data data/processed/congress114 --ridge-model models/ridge-c114 \
  --output reports/linguistic

# Rank residuals and include speech text for manual review.
python -m speeches_ideology.analysis errors \
  --predictions models/bert-base-c114/validation_predictions.csv \
  --data data/processed/congress114 --split val --output reports/bert-errors

# Review the handwritten diagnostic pairs before interpreting their expected directions.
python -m speeches_ideology.analysis challenge --model models/bert-base-c114 \
  --output reports/bert-challenge

# Saved predictions suffice; no model weights or raw text needed.
python -m speeches_ideology.analysis aggregate \
  --predictions models/bert-base-c114/validation_predictions.csv \
  --counts 1 5 10 20 --repeats 100 --seed 42 --output reports/bert-aggregation
```

PMI uses word presence per training speech and base-2 logs. Negative and positive Voteview
scores define descriptive groups; zero scores are excluded. This does not replace the
continuous regression targets. The minimum count is within each group. Ridge coefficients
show signed feature weights, not causal explanations or per-speech attribution.

Error reports rank absolute residuals and summarize fixed target ranges (below -0.2,
-0.2 through 0.2, above 0.2). Without `--data`, they still work but omit speech text. Review
high-error texts manually for negation, sarcasm, mixed views, procedural speech, and keyword
reliance. Speaker-derived targets cannot establish the true ideology of an individual text.

`src/speeches_ideology/resources/diagnostic_pairs.json` contains a small editable set of
negation, sarcasm, mixed-view, and procedural examples. Expected directions are provisional
human judgments, not gold labels. The report records score changes and directional matches;
it does not claim classification accuracy. Ambiguous probes have unspecified directions.
Very short probes also differ from the speeches used for training.

The aggregation experiment includes only politicians with at least the largest requested
speech count. It keeps that cohort fixed across counts and gives each politician equal
weight. Repeated seeded sampling uses nested subsets without replacement. Reported standard
deviations measure variation from choosing speeches, not confidence intervals. The report
also evaluates all available speeches for that same cohort.

### Final baseline comparison

The clone includes BERT validation/test predictions, but not the fitted mean/Ridge models
or prepared data. Restore those artifacts first. If unavailable, use the existing manual
training commands above on train/validation data only. No BERT retraining is needed.
Freeze baseline settings before evaluating the existing test split; do not select settings
using BERT's published test results. The following commands explicitly evaluate the test:

```bash
speeches evaluate --model models/mean-c114 --split test --final-test \
  --output runs/mean-c114-final-test
speeches evaluate --model models/ridge-c114 --split test --final-test \
  --output runs/ridge-c114-final-test
python -m speeches_ideology.analysis compare --predictions \
  runs/mean-c114-final-test/predictions.csv \
  runs/ridge-c114-final-test/predictions.csv \
  runs/bert-base-c114-final-test/predictions.csv \
  --output reports/final-model-comparison
```

The comparison verifies identical speech IDs, politician IDs, and targets across files,
then reports speech and politician MAE, MSE, RMSE, Pearson r, and Spearman rho. It also works
with validation prediction files. It does not infer split provenance from CSV filenames;
keep validation and final-test comparisons separate. Existing historical metrics files
are preserved; new metric calculations include MSE.

For this clone, retrieve the actual BERT weights with `git lfs pull` before inference:
the small LFS pointer alone is not a checkpoint. Dataset downloads and baseline artifacts
are separate from the analysis implementation. Training shell scripts default to CUDA;
on a Mac, use the Python CLI with an appropriate local environment instead.

## Reproducing the validation analyses in Sections 5.2 and 5.3

Run these commands from the repository root with the project environment active. All six analyses
use the validation split

| Analysis | Run command | Inputs and output |
| --- | --- | --- |
| Ideology range | `python scripts/ideology_range.py` | Uses saved BERT validation predictions. Groups speeches by the speaker’s voting-based ideology score and reports MAE and average scores by group. |
| Speech length | `python scripts/text_length.py` | Uses raw speeches and saved BERT validation predictions. Counts words after cleaning and reports MAE for each length group. |
| Paired speech length | `python scripts/paired_text_length.py` | Uses raw speeches, validation labels, and the fitted BERT model. Compares the first 100 words with the full cleaned text of the same speeches containing at least 300 cleaned words. |
| Topic analysis | `python scripts/topic_analysis.py` | Uses raw speeches and saved BERT validation predictions. Assigns topics by distinct keyword matches, labels ties `Mixed`, and labels zero matches `Other`. |
| Feature attribution | `python scripts/bert_feature_attribution.py` | Uses processed validation speeches, Ridge term rankings, and both fitted models. Removes one term at a time. The signed shift is the original score minus the score after removal. |
| Keyword removal | `python scripts/keyword_removal.py` | Uses processed validation speeches, validation labels, Ridge term rankings, and the fitted BERT model. Compares keyword removal with removal of the same number of randomly chosen ordinary words from each speech. The control uses seed 42. |

For keyword removal, use **Edited Speeches MAE** to reproduce the comparison reported in the paper.
**Overall MAE** also includes speeches with no keyword matches, which have identical scores across all
three conditions


## Completed analysis results

Start with [the analysis summary](reports/analysis-summary.txt) and [final comparison table](reports/final-model-comparison/comparison.csv). The analysis code, reports, and baseline final-test predictions are included for review. The recreated prepared dataset and mean/Ridge model files remain local and ignored by Git. Rerunning data-dependent analyses requires those local artifacts or recreating them with the original checksum-matching source files. No BERT retraining was needed. The summary identifies all reports and the remaining limitations. Earlier setup notes above describe the initial clone and may mention artifacts that were absent at that time.
