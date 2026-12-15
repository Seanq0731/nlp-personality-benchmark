# Local validation

Twenty-five behavioral and integration checks passed with Python 3.9.6 and the versions recorded in `requirements-tested.txt`:

```sh
python3 -m unittest discover -s tests -v
```

The tests include the original MiniLM/Ridge checks plus numeric schema validation, companion hashes/cohort alignment, target-independent companion generation, local extractive summaries, network-free numeric CLI execution, chunk token preservation, case-group separation, training-only target scaling, missing-case rejection, and actual gradient updates in fresh tiny RoBERTa models.

## Combined four-workflow run

```sh
python3 -m nlp_benchmark generate --extended --out data/four-arm-demo --cases 80
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m nlp_benchmark run --method all --data-dir data/four-arm-demo --out outputs/four-arm-final --local-files-only
```

Verified: 80 unique fictional cases; all five targets; shared five-fold outer splits; 25 trait/fold rows for each of four workflows and 20 method/trait summary rows in the combined comparison. The three Ridge methods use three-fold inner R² tuning. The two embedding methods use actual cached MiniLM-L6-v2 weights and 384-dimensional vectors. The numeric method consumes 117 simulated export columns. The RoBERTa method in this quick combined run trains the explicitly labeled small random model; all 25 regression heads update and all folds complete.

The original first-version ten-repeat MiniLM run also completed on 80 fictional cases, producing 250 trait/fold rows. Its model revision was `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, now pinned. The base fictional dataset is unchanged by adding companion generation.

## Actual pretrained RoBERTa check

The public `FacebookAI/roberta-base` checkpoint was downloaded into the local ignored cache. Its pinned revision is `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. No private model or participant data was accessed. Model downloads transfer weights into the computer; the generated text is processed locally.

```sh
python3 -m nlp_benchmark generate --out data/roberta-pretrained-check --cases 20 --extended
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m nlp_benchmark run --method roberta --roberta-backend pretrained --roberta-traits TBFI_N --outer-folds 2 --roberta-epochs 1 --roberta-max-length 128 --data-dir data/roberta-pretrained-check --out outputs/roberta-pretrained-check --cache-dir .cache/huggingface --local-files-only
```

Verified: two actual pretrained fine-tuning/evaluation folds for TBFI_N on 20 fictional cases, one epoch and a 128-token limit. Regression-head updates and finite participant-level predictions were checked. The newly initialized regression head was trained in each fold; encoder and head parameters are trainable. Only aggregate fold, trait, chunk and config reports were written. No checkpoints or per-case predictions were saved.

This is a limited integration check, not a completed five-trait/five-fold pretrained benchmark or a reproduction of any research result. That larger mode is implemented and documented but was not run locally. No accuracy, clinical validity, or scientific model-ranking claim follows from these synthetic checks.

## Privacy and reproducibility

No lab datasets, research outputs, environment credentials, or private model artifacts were read or uploaded. Generated inputs/results, downloaded weights and caches are excluded from Git. A clone regenerates fictional inputs and may download public model weights. No paid inference API was used. Run configs record input/companion hashes, model revisions, backend scope, fold/training settings and package versions. Small numerical differences can occur across hardware and package versions.
