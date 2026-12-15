# NLP Personality Benchmark — Four Synthetic Workflows

A local portfolio demonstration of four NLP/personality prediction workflows adapted from Sean Qin's research scripts. Every interview, ID, summary, numeric feature value, target score, and reported model metric generated here is fictional. No lab dataset or historical result is included or reproduced.

| Workflow | Demonstration | Important scope |
| --- | --- | --- |
| `liwc` | StandardScaler + nested-CV Ridge on 117 named numeric export columns | Simulated feature exports, not an implementation of the LIWC dictionary or actual LIWC scoring |
| `minilm` | Frozen MiniLM transcript embeddings + nested-CV Ridge | Real pretrained local encoder, invented transcripts and targets |
| `summary` | Frozen MiniLM summary embeddings + nested-CV Ridge | Local extractive summaries of fictional transcripts; no LLM summarization calls |
| `roberta` | Chunk-level RoBERTa regression with case-grouped splits and prediction pooling | Includes a lightweight random-model smoke mode and a separate actual pretrained fine-tuning mode |

These demonstrate software behavior. They do not substantiate resume metrics, validate personality inference, or establish empirical rankings of the methods.

## Setup

Use Python 3.9+ in this folder. If needed, create an isolated environment and install dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements-tested.txt` records the exact versions used locally. Pretrained models run locally on CPU. Their first use may download public weights; there is no inference API, API key, or paid model request. Model revisions are pinned in the source and recorded in run configs. `--local-files-only` disables downloads; `--cache-dir .cache/huggingface` selects a Git-ignored local cache.

## Run all four workflows

```sh
python3 -m nlp_benchmark generate --extended --out data/four-arm-demo --cases 80
python3 -m nlp_benchmark run --method all --data-dir data/four-arm-demo --out outputs/four-arm-demo
```

**The default RoBERTa backend in this quick demonstration is `tiny-random`.** It trains a small randomly initialized `RobertaForSequenceClassification` with a toy hash tokenizer. Its output method is explicitly `roberta_tiny_random_smoke`. It verifies gradients, group splits and pooling; its scores are not pretrained RoBERTa performance.

The other three workflows in that command use the actual simulated numeric exports or the real frozen MiniLM encoder. All four use the same outer case folds. They save per-method reports and `method_comparison_SYNTHETIC.csv`; validation-scope columns identify the different demonstrations. The comparison is an execution report, not evidence of a scientific winner.

For cached models with download access disabled, add `--local-files-only` and optionally set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

Existing data and output directories are never overwritten. If these example directories already exist, choose new destinations. Older generated inputs without companions still work for `--method minilm`; regenerate into a new directory with `--extended` before using LIWC or summaries.

## Run an individual workflow

```sh
python3 -m nlp_benchmark run --method liwc --data-dir data/four-arm-demo --out outputs/numeric-export
python3 -m nlp_benchmark run --method summary --data-dir data/four-arm-demo --out outputs/summary-embeddings
python3 -m nlp_benchmark run --method minilm --data-dir data/four-arm-demo --out outputs/raw-embeddings
```

`--pooling max` and `--pca-components 10` apply to the embedding/Ridge workflows. PCA dimensions are validated against every inner training fold. LIWC Ridge follows the reviewed source's scaling + Ridge pipeline without PCA. The default is five outer folds and one repeat; `--repeats 10` restores the Ridge source's ten-repeat setting. The three inner Ridge folds maximize R² over alphas 0.001–1000. `--outer-folds` changes the shared outer fold count.

## Actual pretrained RoBERTa fine-tuning

Use the pretrained backend explicitly. A small local validation command is:

```sh
python3 -m nlp_benchmark generate --out data/roberta-check --cases 20
python3 -m nlp_benchmark run --method roberta --roberta-backend pretrained --roberta-traits TBFI_N --outer-folds 2 --roberta-epochs 1 --roberta-max-length 128 --data-dir data/roberta-check --out outputs/roberta-check --cache-dir .cache/huggingface
```

This downloads the pinned public `FacebookAI/roberta-base` checkpoint if it is absent, initializes a regression head, and fine-tunes the encoder and head. The checkpoint is about 500 MB and CPU fine-tuning takes substantially more time and memory than the tiny smoke mode. Add `--local-files-only` after caching it. Omit `--roberta-traits` to run all five traits; use the default five folds for a larger demonstration. `--method all --roberta-backend pretrained` includes actual pretrained fine-tuning in the combined run.

For each trait and outer fold, a fresh model is initialized. The outer training cases are divided into optimizer and validation cases, retaining all chunks from one case in the same group. Target mean/SD come only from optimizer cases. Fixed epochs train standardized chunk targets; validation is monitored after training and does not select an epoch or tune hyperparameters. Test chunk predictions are unscaled and mean-pooled into one prediction per held-out case. No checkpoints or case-level predictions are saved.

The demo uses non-overlapping token windows, AdamW, gradient clipping, and a fixed learning rate. This is a documented adaptation of the source's sentence-packed Hugging Face Trainer workflow, rather than an exact reproduction of its full training recipe. RoBERTa's inner holdout is not nested hyperparameter CV. The default demo uses one epoch and 128 tokens; the reviewed source used two epochs and 384 tokens.

## Fictional input provenance

The base generator creates unique `DEMO_...` IDs, new everyday-activity descriptions, and toy 0–100 targets for `TBFI_E/A/C/N/O`. No distributions or parameters were fitted to lab participants. The names illustrate the reviewed schema; they are not scored questionnaire responses.

`--extended` adds a hash-checked companion table containing:

- The 117 feature column names consumed by the original LIWC regression script. `WC` is the fictional transcript word count; other numeric values are seeded random placeholders independent of target scores. No proprietary LIWC dictionary, participant feature exports, or real LIWC scores are included.
- A `Summary` containing the first six sentences of each invented template transcript. This represents precomputed summary input, not the original project's LLM summary-generation procedure.

The loader validates exact schemas, finite values, unique IDs, matching cohorts, and file hashes. Companion rows are aligned by ID rather than assumed to have the same row order. Origin markers and hashes check consistency; they do not prove arbitrary replacement files are fictional. Use this project's generator.

## Evaluation and outputs

Frozen MiniLM vectors are computed before CV without fitting to these cases. Scaling, optional PCA, and Ridge are fitted inside training folds. One row per unique case allows row-level outer KFold to isolate cases; this is not a general repeated-measures loader. The RoBERTa extension explicitly expands and splits chunks using their case owner.

Reports include MAE, R², Pearson correlation, and training-median-split AUC/F1. The latter are exploratory diagnostics of continuous regression predictions, not independently trained classifiers. Summaries are means/sample standard deviations of fold metrics with valid-fold counts, not pooled out-of-fold estimates or confidence intervals. The training-mean baseline uses the outer training cases. Repeated CV has no independent confirmatory test set.

Per-method outputs include `<method>_summary_SYNTHETIC.csv`, `<method>_fold_metrics_SYNTHETIC.csv`, aggregate chunk diagnostics where applicable, and config JSON. A single-method run keeps `run_config_SYNTHETIC.json`; combined runs write method-specific configs and a comparison CSV. Configs record validation scope, input hashes, settings, package versions, and model provenance.

Generated inputs, outputs, model caches, weights, and credentials are excluded from Git. Reports contain no case IDs, interview text, row-level embeddings, or individual predictions. Regenerate fictional inputs after cloning.

## Verification and contributions

```sh
python3 -m unittest discover -s tests -v
```

Tests cover synthetic provenance/alignment, original Ridge behavior, training-fold preprocessing, chunk preservation, case separation, target normalization, per-case pooling, and real parameter updates in a tiny RoBERTa model. See [docs/VALIDATION.md](docs/VALIDATION.md) for the exact end-to-end runs and limits, and [docs/SOURCE_REVIEW.md](docs/SOURCE_REVIEW.md) for source provenance and adaptation choices.

The new generator, validation, CLI, packaging, and tests are portfolio additions. The four-arm method structure comes from Sean's reviewed project scripts; historical line-by-line authorship and empirical claims were not independently audited. DistilBERT has not been located in those files. This repository does not claim ownership of LIWC, MiniLM, RoBERTa, sklearn algorithms, or questionnaire instruments.

Published for portfolio review at Sean Qin's direction. No project-wide open-source license has been added; third-party components and instruments retain their applicable licenses and rights.
