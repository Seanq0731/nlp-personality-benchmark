"""Local synthetic-data CLI; model downloads are optional and contain no inputs."""
import argparse
import importlib.metadata
import json
from pathlib import Path

from .data import generate, load, TRAITS
from .evaluation import evaluate, Settings
from .text import encode_documents

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fictional MiniLM + Ridge benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("generate", help="Create wholly fictional local inputs")
    generator.add_argument("--out", type=Path, default=Path("data/synthetic"))
    generator.add_argument("--cases", type=int, default=80)
    generator.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("run", help="Encode fictional text locally, then evaluate Ridge")
    run.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    run.add_argument("--out", type=Path, default=Path("outputs/demo"))
    run.add_argument("--pooling", choices=("mean", "max"), default="mean")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--pca-components", type=int)
    run.add_argument("--local-files-only", action="store_true", help="Disallow model downloads")
    run.add_argument("--cache-dir", type=Path, help="Optional local model-cache location")
    args = parser.parse_args(argv)
    if args.command == "generate":
        print("Generated fictional inputs:", generate(args.out, args.cases, args.seed))
        return 0
    if args.out.exists():
        raise FileExistsError("Choose a new output directory; nothing overwritten")
    frame, manifest = load(args.data_dir)
    settings = Settings(repeats=args.repeats, pca_components=args.pca_components)
    # Preflight validation occurs before loading/download of model weights.
    from .evaluation import validate_settings
    validate_settings(settings, len(frame))
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Encoding fictional text locally with", MODEL, flush=True)
    encoder = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu", local_files_only=args.local_files_only,
                                  cache_folder=str(args.cache_dir) if args.cache_dir else None,
                                  token=False, trust_remote_code=False)
    x, lengths = encode_documents(frame["Transcript"].tolist(), encoder, args.pooling)
    print("Running nested Ridge cross-validation...", flush=True)
    summary, folds, config = evaluate(x, frame[list(TRAITS)].to_numpy(), settings)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scikit-learn", "sentence-transformers", "transformers", "torch")}
    config.update(origin=manifest["origin"], input_sha256=manifest["sha256"], n_cases=len(frame),
                  model=MODEL, pooling=args.pooling, embedding_dimensions=int(x.shape[1]),
                  model_revision=getattr(encoder[0].auto_model.config, "_commit_hash", None),
                  max_sequence_length=int(encoder.max_seq_length), versions=versions,
                  label_scale="Fictional 0-100; not scored questionnaire responses",
                  interpretation="Exploratory synthetic demonstration; no historical result reproduced",
                  outputs="Aggregate reports only; no row-level predictions or embeddings saved")
    args.out.mkdir(parents=True, exist_ok=False)
    summary.to_csv(args.out / "minilm_ridge_summary_SYNTHETIC.csv", index=False)
    folds.to_csv(args.out / "minilm_ridge_fold_metrics_SYNTHETIC.csv", index=False)
    lengths.to_csv(args.out / "minilm_chunking_summary_SYNTHETIC.csv", index=False)
    (args.out / "run_config_SYNTHETIC.json").write_text(json.dumps(config, indent=2) + "\n")
    print(summary[["trait", "model_mae_mean", "baseline_mae_mean"]].to_string(index=False))
    print("Saved fictional aggregate reports:", args.out)
    print("No lab records or API services used. These are not research findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
