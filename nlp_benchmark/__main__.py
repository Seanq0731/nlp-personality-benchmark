"""Four-arm synthetic-data CLI. No private research input or inference API."""
import argparse
from dataclasses import replace
import importlib.metadata
import json
from pathlib import Path

import pandas as pd

from .data import generate, load, TRAITS
from .evaluation import evaluate, Settings, validate_settings
from .extensions import load_companions
from .feature_schema import LIWC_COLUMNS
from .text import encode_documents

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Four-arm fictional NLP benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("generate", help="Create wholly fictional local inputs")
    generator.add_argument("--out", type=Path, default=Path("data/synthetic"))
    generator.add_argument("--cases", type=int, default=80)
    generator.add_argument("--seed", type=int, default=42)
    generator.add_argument("--extended", action="store_true", help="Include simulated numeric exports and extractive summaries")
    run = commands.add_parser("run", help="Run selected workflow(s) on fictional inputs")
    run.add_argument("--method", choices=("minilm", "liwc", "summary", "roberta", "all"), default="minilm")
    run.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    run.add_argument("--out", type=Path, default=Path("outputs/demo"))
    run.add_argument("--pooling", choices=("mean", "max"), default="mean")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--outer-folds", type=int, default=5)
    run.add_argument("--pca-components", type=int)
    run.add_argument("--local-files-only", action="store_true", help="Disallow pretrained model downloads")
    run.add_argument("--cache-dir", type=Path, help="Optional local model-cache location")
    run.add_argument("--roberta-backend", choices=("tiny-random", "pretrained"), default="tiny-random")
    run.add_argument("--roberta-traits", choices=TRAITS, nargs="+", default=list(TRAITS))
    run.add_argument("--roberta-epochs", type=int, default=1)
    run.add_argument("--roberta-batch-size", type=int, default=4)
    run.add_argument("--roberta-max-length", type=int, default=128)
    run.add_argument("--roberta-learning-rate", type=float, default=2e-5)
    args = parser.parse_args(argv)
    if args.command == "generate":
        print("Generated fictional inputs:", generate(args.out, args.cases, args.seed, extended=args.extended))
        return 0
    if args.out.exists():
        raise FileExistsError("Choose a new output directory; nothing overwritten")
    frame, manifest = load(args.data_dir)
    settings = Settings(outer_folds=args.outer_folds, repeats=args.repeats, pca_components=args.pca_components)
    validate_settings(settings, len(frame))
    methods = ["liwc", "minilm", "summary", "roberta"] if args.method == "all" else [args.method]
    companions = (load_companions(args.data_dir, frame, manifest)
                  if any(method in methods for method in ("liwc", "summary")) else None)
    if methods == ["roberta"] and args.pca_components is not None:
        raise ValueError("PCA is a Ridge-only option")
    training = None
    if "roberta" in methods:
        from .roberta import Training, validate_training
        training = Training(backend=args.roberta_backend, epochs=args.roberta_epochs,
                            batch_size=args.roberta_batch_size, max_length=args.roberta_max_length,
                            learning_rate=args.roberta_learning_rate, local_files_only=args.local_files_only,
                            cache_dir=str(args.cache_dir) if args.cache_dir else None)
        validate_training(training)
    encoder = None
    if any(method in methods for method in ("minilm", "summary")):
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        encoder = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu",
                                      local_files_only=args.local_files_only,
                                      cache_folder=str(args.cache_dir) if args.cache_dir else None,
                                      token=False, trust_remote_code=False)
    results = []
    target = frame[list(TRAITS)].to_numpy()
    for method in methods:
        print("Running fictional method:", method, flush=True)
        diagnostics = None
        if method == "roberta":
            from .roberta import evaluate_roberta
            summary, folds, config, diagnostics = evaluate_roberta(
                frame["Transcript"].tolist(), target, replace(settings, pca_components=None),
                training, traits=tuple(args.roberta_traits))
            name = "roberta_pretrained" if training.backend == "pretrained" else "roberta_tiny_random_smoke"
            scope = "PRETRAINED_FINETUNING_ON_FICTIONAL_DATA" if training.backend == "pretrained" else "SMOKE_TEST_RANDOM_MODEL_NO_PRETRAINING"
        else:
            if method == "liwc":
                x = companions[list(LIWC_COLUMNS)].to_numpy(dtype=float)
                name, scope = "liwc_schema_ridge", "SIMULATED_NUMERIC_EXPORT_NOT_REAL_LIWC_SCORES"
            else:
                column = frame["Transcript"] if method == "minilm" else companions["Summary"]
                x, diagnostics = encode_documents(column.tolist(), encoder, args.pooling)
                name = "minilm_ridge" if method == "minilm" else "summary_minilm_ridge"
                scope = "FROZEN_MINILM_FICTIONAL_TEXT" if method == "minilm" else "LOCAL_EXTRACTIVE_SUMMARIES_NOT_LLM_SUMMARIES"
            ridge_settings = replace(settings, pca_components=None) if method == "liwc" else settings
            summary, folds, config = evaluate(x, target, ridge_settings)
            config.update(embedding_dimensions=int(x.shape[1]), model="Ridge")
            if method in ("minilm", "summary"):
                config.update(model=MODEL, model_revision=MODEL_REVISION, pooling=args.pooling,
                              max_sequence_length=int(encoder.max_seq_length))
        config.update(origin=manifest["origin"], input_sha256=manifest["sha256"], n_cases=len(frame),
                      method=name, validation_scope=scope, label_scale="Fictional 0-100; not scored questionnaire responses",
                      interpretation="Synthetic software demonstration; no historical result reproduced",
                      outputs="Aggregate reports only; no row-level predictions or embeddings saved")
        if companions is not None and method in ("liwc", "summary"):
            config["companion_sha256"] = manifest["companions"]["sha256"]
        summary.insert(0, "method", name)
        summary.insert(1, "validation_scope", scope)
        folds.insert(0, "method", name)
        results.append((name, summary, folds, diagnostics, config))
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scikit-learn", "sentence-transformers", "transformers", "torch")}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, summary, folds, diagnostics, config in results:
        config["versions"] = versions
        summary.to_csv(args.out / f"{name}_summary_SYNTHETIC.csv", index=False)
        folds.to_csv(args.out / f"{name}_fold_metrics_SYNTHETIC.csv", index=False)
        if diagnostics is not None:
            diagnostic_name = "minilm_chunking" if name == "minilm_ridge" else name + "_chunking"
            diagnostics.to_csv(args.out / f"{diagnostic_name}_summary_SYNTHETIC.csv", index=False)
        config_name = "run_config_SYNTHETIC.json" if len(results) == 1 else name + "_config_SYNTHETIC.json"
        (args.out / config_name).write_text(json.dumps(config, indent=2) + "\n")
        print(summary[["method", "trait", "model_mae_mean", "baseline_mae_mean"]].to_string(index=False))
    if len(results) > 1:
        comparison = pd.concat([result[1] for result in results], ignore_index=True)
        comparison["interpretation"] = "Synthetic demonstration only; see per-method validation scope in configs"
        comparison.to_csv(args.out / "method_comparison_SYNTHETIC.csv", index=False)
    print("Saved fictional aggregate reports:", args.out)
    print("No lab records or API services used. These are not research findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
