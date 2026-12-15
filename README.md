# NLP Personality Benchmark — Synthetic MiniLM Demo

A reproducible demonstration of frozen MiniLM text embeddings plus nested-cross-validated Ridge regression for five fictional personality targets. It adapts the selected Arm 2 workflow from Sean Qin's NLP benchmarking project.

**All texts, case IDs, target scores, and resulting metrics in this demo are independently invented.** They are not transformed, sampled, or paraphrased lab records. The project does not reproduce the research results on Sean's resume or establish that personality can be reliably inferred from text.

## Run locally

Use Python 3.9+ in this project folder. Install dependencies in an isolated environment if needed:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The exact package versions used for verification are recorded in `requirements-tested.txt`.

Generate 80 fictional cases, then run the real MiniLM encoder and Ridge benchmark:

```sh
python3 -m nlp_benchmark generate
python3 -m nlp_benchmark run
```

The first encoder run may download the public `sentence-transformers/all-MiniLM-L6-v2` model at the revision recorded in `docs/VALIDATION.md`. Text encoding runs locally on CPU. There is no LLM API, API key, or paid API request. For a cached model with downloads disabled:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m nlp_benchmark run --local-files-only
```

Existing data and output directories are never overwritten. If the example outputs already exist, choose a new output path. To match the reviewed source's ten-repeat setting:

```sh
python3 -m nlp_benchmark run --local-files-only --repeats 10 --out outputs/ten-repeat-demo
```

The quick default is one repeat. Optional `--pooling max` and `--pca-components 10` allow the corresponding workflow variants. PCA dimensions must fit every inner training fold. `--cache-dir .cache/minilm` selects a project-local cache for a model download; it is excluded from Git.

## Methods and evaluation

1. Split each invented interview into chunks within the encoder's token limit.
2. Encode chunks with frozen MiniLM; pool their vectors into one vector per case.
3. Evaluate each target with shared five-fold outer cross-validation, repeated as configured.
4. Select Ridge alpha from `0.001, 0.01, 0.1, 1, 10, 100, 1000` using three inner folds and R².
5. Fit scaling and optional PCA inside the tuned pipeline, using training folds only.
6. Compare predictions with the outer-training target mean.

The reports include MAE, R², Pearson correlation, and exploratory median-split AUC/F1. The binary cutoff comes from each outer training fold; these are thresholded regression diagnostics, not a separately trained or calibrated classifier. Summaries are means and sample standard deviations of fold metrics; they are not pooled out-of-fold metrics or confidence intervals. Undefined diagnostics have explicit valid-fold counts.

RepeatedKFold splits rows. The loader enforces one unique fictional ID per row, so a case cannot appear in both fit and validation within a fold. This is not a general grouped/repeated-measures evaluation. Scores are reused across repeats by design, and there is no independent confirmatory test set.

The frozen encoder can be applied before cross-validation because this demo does not fit or fine-tune it on the synthetic cases. Scaling, PCA, and Ridge are fitted within folds.

## Fictional inputs

The generator uses new, handwritten everyday-activity descriptions, three hand-chosen language patterns per trait, random combinations, and noisy 0–100 scores. Some texts are deliberately long enough to exercise chunking. No distributions, wording, effects, or noise levels were estimated from lab records.

The schema retains `ID`, `Transcript`, and `TBFI_E/A/C/N/O` names to illustrate the reviewed code contract. Those labels do not make the invented values actual questionnaire scores. Language and labels share generator-defined associations, so demo performance and model rankings must not be generalized to real participants.

Only `data/synthetic/fictional_interviews.csv` and its generated `manifest.json` are accepted by the CLI. The manifest verifies origin labeling, schema, case count, and file hash. This is an input consistency check, not proof that arbitrary externally substituted data is fictional. Use this project's generator rather than lab files.

## Outputs

| File under the selected output directory | Contents |
| --- | --- |
| `minilm_ridge_summary_SYNTHETIC.csv` | Five trait-level summaries of fold metrics, with valid-fold counts |
| `minilm_ridge_fold_metrics_SYNTHETIC.csv` | Aggregate errors, diagnostics, fold sizes, and selected alpha per trait/fold |
| `minilm_chunking_summary_SYNTHETIC.csv` | One aggregate row describing chunk counts and token lengths |
| `run_config_SYNTHETIC.json` | Synthetic input hash, evaluation settings, model revision when available, and package versions |

No row-level predictions, text copies, embeddings, or participant identifiers are saved in the output reports. Generated inputs, outputs, model caches, credentials, and downloaded weights are excluded from Git. Regenerate the fictional inputs after cloning.

## Verification

```sh
python3 -m unittest discover -s tests -v
```

Tests use invented text, temporary synthetic inputs, and small toy matrices. They cover reproducibility, input integrity, duplicate IDs, invalid values, overwrite protection, chunk limits, word preservation, pooling, nested preprocessing isolation, PCA limits, shared folds, aggregate consistency, and training-derived binary thresholds. Unit tests do not download a model. A separate end-to-end run exercised the actual cached MiniLM encoder; see [docs/VALIDATION.md](docs/VALIDATION.md).

## Scope and contributions

This first repository version implements the selected **MiniLM + Ridge** workflow. The LIWC, summary-embedding, and RoBERTa scripts were inventoried and screened as source; their complete pipelines are not included or validated here. DistilBERT has not been located in the reviewed files. No historical 6% improvement or other resume result is claimed as a result of this demonstration.

Five text helpers were adapted from `arm2_embeddings_ridge.py`; nested Ridge evaluation preserves its main method choices. The fictional generator, manifest loader, unique-ID checks, aggregate chunk report, strict overwrite handling, CLI, tests, and packaging are portfolio additions. See [docs/SOURCE_REVIEW.md](docs/SOURCE_REVIEW.md) for exact scope and changes.

Sean identifies these scripts as associated with his research work. Historical line-by-line authorship and rights have not been independently audited. The MINI interviewer and SPAN longitudinal/calibration projects are separate repositories.

This repository remains private. No open-source license is granted here; public redistribution of lab-associated code requires the appropriate authorization.
