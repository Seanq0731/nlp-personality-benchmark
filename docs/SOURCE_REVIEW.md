# Source review and adaptation

## Access boundaries

Only these four Python sources were inspected in the authorized Sean folder:

- `arm1_liwc_ridge.py`
- `arm2_embeddings_ridge.py`
- `arm3_summaries_embeddings_ridge.py`
- `arm4_roberta_chunks.py`

Research CSVs, result folders, participant records, embeddings, model artifacts, and environment/configuration files were not opened or transferred. None of the research scripts was imported or executed on RIS. Static standard-library inspection and source-only archive creation were the only commands run there; existing source files were not changed.

The source screen checked common credential patterns, credential-valued assignments, and long non-docstring text literals. A standalone 469-character module string after the future import in Arm 1 was withheld rather than displayed. Its AST position showed it was an unused expression; that expression was removed from the transferred copy only. This did not certify its contents as safe. No other credential or long embedded-text flags were found by that screen; it is not an exhaustive proof against every possible secret or data format.

The four source copies remain in separate local review staging. This repository now contains adaptations of all four workflow types, with new synthetic input preparation and local evaluation code. No raw research source archive, original CSV, result file, or withheld text literal is uploaded.

## Source-only findings

| Script | Supported by the inspected source | Limits of this review |
| --- | --- | --- |
| Arm 1 | 117 explicit numeric feature columns; scaling, Ridge, R² tuning, repeated nested CV | Implemented with simulated numeric exports; actual LIWC scoring and historical results not reproduced |
| Arm 2 | Default MiniLM-L6-v2 encoder; text chunking/pooling; five TBFI targets; scaling, optional PCA and Ridge; R²-based tuning; repeated nested CV | Selected for this fictional demo; no historical result files inspected |
| Arm 3 | Expects already prepared summaries; MiniLM chunk/pool, PCA, Ridge and nested CV | Implemented with new local extractive summaries; original LLM summaries/generation and results not inspected |
| Arm 4 | Fresh regression model per trait/fold; optimizer/validation/test case separation; training-only label scaling; mean-pooling chunk predictions | Adapted and tested with random-tiny and actual pretrained RoBERTa on fictional data; original checkpoints/results not inspected; no DistilBERT claim |

Arm 2's input schema uses `ID`, `Transcript`, and `TBFI_E`, `TBFI_A`, `TBFI_C`, `TBFI_N`, `TBFI_O`. Its original defaults include five outer folds, ten repeats, three inner folds, seed 42, and Ridge alphas 0.001–1000. Tuning maximizes R². Its baseline is the outer-training target mean. AUC/F1 are obtained by thresholding continuous targets/predictions at the training median.

The original output prefix is `arm2_embeddings_ridge_<pooling>` with an optional `_pca<n>` suffix. It writes `_length_check.csv`, `_fold_metrics.csv`, and `_summary.csv`. Those existing output files were not read. The original length report is row-level; the new demo replaces it with one aggregate row.

## Adaptation details

| Area | Retained or changed |
| --- | --- |
| Text helpers | Adapted `split_sentences`, `token_count`, `split_long_chunk_by_tokens`, `chunk_text_for_encoder`, and `pool_embeddings` from Arm 2 |
| Token budget | Account for the tokenizer's reported special-token count; permit short test limits instead of a minimum eight-token content budget |
| Retokenization | Reject any decoded/re-encoded chunk still over the model limit, rather than silently truncating |
| Encoding | Frozen local MiniLM, one pooled vector per unique fictional case; no model fine-tuning |
| Statistical workflow | Preserve shared repeated outer folds, inner R² Ridge tuning, fold-fitted scaling/PCA, training-mean baseline, and median-split diagnostics |
| Practical defaults | One quick-demo repeat; `--repeats 10` restores the reviewed repeat count. Use one fitting worker for predictable local behavior |
| Identity | Enforce unique fictional IDs; do not label row-level KFold as a general participant-group splitter |
| Input scope | New fictional generator and manifest/hash/schema validation; remove arbitrary lab-CSV CLI and the original first-114-row cutoff |
| PCA | Validate dimensions against the smallest inner training fold, rather than only the outer training matrix |
| Reports | New explicitly synthetic filenames; aggregate lengths, fold metrics, and trait summaries; no case-level embeddings/predictions saved |
| Robustness | Raise on fit failures, reject invalid values, refuse existing destinations, record undefined-metric counts and model/package configuration |

The fictional label scale and text generator are new conventions. This repository neither reconstructs questionnaire scoring nor establishes equivalence to historical research data, summaries, or fitted model results. Repeated CV is exploratory and does not supply an independent confirmation of any original finding.

## Source hashes

The original Arm 2 source SHA-256 was `b99c8fa94d12979ec1c6baafd250cbf833292d7aa16a11d4241d5804c3978f5d`. The reviewed copy was transferred unchanged. The code in this repository is a documented adaptation rather than a byte-for-byte archive of that script.

Authorship is represented as work associated with Sean's project, with ChatGPT-assisted portfolio preparation. It does not claim ownership of pretrained MiniLM, scikit-learn algorithms, the Big Five construct, or questionnaire instruments. The repository was made public at Sean Qin's direction for portfolio review. No project-wide open-source license has been added, and third-party rights remain distinct from the adaptation.


## Additional workflows

`feature_schema.py` retains only Arm 1's 117 numeric-export column names. `extensions.py` supplies reproducible random placeholders and a word-count column for the entirely fictional transcripts. It contains no LIWC dictionary and does not calculate actual LIWC scores. Numeric-export Ridge uses the same reviewed StandardScaler/Ridge/R² nested-CV recipe. Optional PCA remains limited to embedding methods.

Arm 3's source consumes a summary column; it does not generate the summaries itself. The adaptation uses the same MiniLM encoder and Ridge evaluator as the transcript method. Its newly written summary preparation keeps six sentences of fictional template text and uses no labels or API. This demonstrates a summary-input workflow without claiming to reproduce LLM-generated research summaries.

`roberta.py` adapts the case-index grouping, inner optimizer/validation split, training-only target standardization, fresh model per trait/fold, and mean-pooling structure from Arm 4. It uses explicit PyTorch training loops instead of Hugging Face Trainer, with no checkpoint/log artifacts. It changes sentence packing to non-overlapping token windows, uses a fixed learning rate without the source's warmup schedule, and defaults to one epoch/128 tokens instead of two epochs/384 tokens. Validation is monitored after the fixed training period; no early stopping or best-checkpoint selection is claimed. The outer splits now share the same RepeatedKFold plan as the Ridge workflows.

The lightweight backend uses a new hash tokenizer and a small random RoBERTa configuration for training tests. The separate pretrained backend uses the actual public roberta-base weights. Both execute gradients; only the pretrained backend has pretrained language representations. Reports distinguish them explicitly. No private fitted model or checkpoint was used.

The Ridge methods use nested tuning; RoBERTa uses an inner validation holdout with fixed training settings. The generated numeric features, extractive summaries, random-model mode, and different effective optimizer cohorts make this a software demonstration rather than an empirical comparison of the original research arms.
