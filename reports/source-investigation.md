# Source and method decisions

Investigation and setup: December 3, 2026 (America/Los_Angeles).

The initial corpus is the daily edition of the 114th Congress, 2015–2016. Stanford's
published archive includes speech text, parsed descriptions, and a speech-to-speaker
map. Only these members were retrieved, using byte ranges against the remote ZIP's
central directory. Upstream bigram tables were not used: TF-IDF must learn its own
vocabulary on the training split. Mixing bound/daily editions would duplicate debates.

Stanford describes a source-provided automated parser and speaker matching process.
Our checks verify structural consistency and identity joins; they do not establish
the truth of every upstream OCR transcription or attribution. No new manual audit
or annotation was performed. The upstream speaker map covers 67,971 of 112,290 parsed
speech records; some unmapped records are institutional speech or otherwise excluded
by the source's matching rules.

The source's `speakerid` combines a Congress, its own person identifier, and chamber;
it must not be treated as Voteview ICPSR. Stanford cites congress-legislators commit
`1473ea983d5538c25f5d315626445ab038d8141b`. Exact normalized natural keys into that same
snapshot yield Bioguide IDs, which match Voteview member rows uniquely for Congress 114
and chamber. Every one of 537 voting speaker profiles matched; five nonvoting profiles
were excluded. State, party, district, and service-time consistency checks passed for
the retained records. Forty-four speech/map chamber disagreements were excluded.

Target: actual Voteview `nominate_dim1`. No party-derived numerical targets are used.
The supervision belongs to legislators and is shared across their speeches. These
are estimates of roll-call positions, not speech-content annotations. The snapshot
downloaded in 2026 may include later career information; this experiment is retrospective.

MITweet's useful structures were adapted: separate download/prepare/train/evaluate/predict
commands; validation selection; stored provenance/settings/predictions; safe new output
directories; reproducible seeds; explicit CUDA checks; and owner-launched fitting.
Its categorical labels, class balancing, smoothing, BERTweet normalization, relevance
head, and temperature calibration were not carried into this continuous task.

DistilRoBERTa is a general English encoder with a single scalar regression head.
Speech chunks sample the document across its length and are aggregated before the
speech-level loss. A fixed chunk cap bounds memory but can omit content. The baseline
uses the full speech. A blend remains an untested candidate; its separate owner-run
weight selector must beat both component models on validation MAE before calling the
blend supported.

No fitting or final-test performance evaluation was run. Prepared test records were
read only by data integrity checks. GPU validation used matrix multiplication and
pretrained encoder inference, not backward propagation or an optimizer step.

Sources:

- [Stanford dataset, documentation, and license](https://data.stanford.edu/congress_text)
- [Stanford codebook](https://stacks.stanford.edu/file/druid:md374tz9962/codebook_v4.pdf)
- [Voteview member data documentation](https://voteview.com/articles/data_help_members)
- [Voteview Congress 114 members](https://voteview.com/static/data/out/members/HS114_members.csv)
- [Pinned identity source](https://github.com/unitedstates/congress-legislators/tree/1473ea983d5538c25f5d315626445ab038d8141b)
- [DistilRoBERTa model card](https://huggingface.co/distilbert/distilroberta-base)
- [Transformers RoBERTa regression API](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/roberta)
