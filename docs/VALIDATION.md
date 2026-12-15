# Local validation

Fourteen behavioral checks passed with Python 3.9.6 and the package versions in `requirements-tested.txt`:

```sh
python3 -m unittest discover -s tests -v
```

The actual cached MiniLM model was also used for a complete local run:

```sh
python3 -m nlp_benchmark generate --cases 80
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m nlp_benchmark run --local-files-only --repeats 10
```

Verified configuration and output structure:

- 80 independently generated fictional cases, with one unique case ID per row.
- `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; this revision is pinned for later runs.
- 384-dimensional frozen embeddings and an encoder limit of 256 tokens.
- 88 chunks in total, with one or two chunks per case; no supplied chunk exceeded 256 tokens.
- Five outer folds, ten repeats, three inner folds, five targets: 250 aggregate trait/fold rows.
- Five trait-summary rows and one aggregate chunking-summary row.
- No case IDs or transcript columns in the generated CSV reports; no row-level embeddings or predictions saved.

This local verification used cached weights, with model-download access disabled. It made no paid API calls and did not read lab data. Generated inputs/results are excluded from Git, so a clone must regenerate them. Small numerical differences can occur across library versions and hardware.

The fictional generator intentionally associates language patterns with toy scores. Its model metrics are demonstrations of program execution, not estimates of research performance. This validation does not reproduce a resume result, establish clinical/psychometric validity, or validate the other three research arms.
