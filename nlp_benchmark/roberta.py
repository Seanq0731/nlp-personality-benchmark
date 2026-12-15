"""Case-grouped RoBERTa chunk regression, adapted from the Arm 4 workflow.

The tiny-random backend is a training smoke test, not pretrained RoBERTa.
The pretrained backend fine-tunes the actual public roberta-base checkpoint.
No checkpoints, text records, or case-level predictions are written.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import re

import numpy as np
import pandas as pd

from .data import TRAITS
from .evaluation import outer_splits, score_fold, summarize

PRETRAINED_MODEL = "FacebookAI/roberta-base"


@dataclass(frozen=True)
class Training:
    backend: str = "tiny-random"
    epochs: int = 1
    batch_size: int = 4
    max_length: int = 128
    val_fraction: float = 0.15
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    local_files_only: bool = False
    cache_dir: str = None
    revision: str = None


class TinyTokenizer:
    """Hash-based synthetic tokenizer; no learned vocabulary or pretrained semantics."""
    pad_token_id = 1
    vocab_size = 256

    def encode(self, text, add_special_tokens=False, **kwargs):
        words = re.findall(r"\w+|[^\w\s]", text.lower())
        ids = [4 + int.from_bytes(sha256(word.encode()).digest()[:4], "big") % 252 for word in words]
        return self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [0, *ids, 2]


def validate_training(training):
    if training.backend not in ("tiny-random", "pretrained"):
        raise ValueError("Unknown RoBERTa backend")
    if any(type(v) is not int or v < 1 for v in (training.epochs, training.batch_size)):
        raise ValueError("Epochs and batch size must be positive integers")
    if type(training.max_length) is not int or not 8 <= training.max_length <= 512:
        raise ValueError("RoBERTa maximum length must be 8-512 tokens")
    if not 0 < training.val_fraction < 0.5:
        raise ValueError("Validation fraction must be between zero and 0.5")
    if (not math.isfinite(training.learning_rate) or training.learning_rate <= 0
            or not math.isfinite(training.weight_decay) or training.weight_decay < 0):
        raise ValueError("Invalid optimizer settings")


def split_training_cases(indices, fraction, seed):
    indices = np.asarray(indices, dtype=int)
    if len(indices) < 3 or not 0 < fraction < 0.5:
        raise ValueError("Need at least three unique training cases and a valid validation fraction")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate cases in outer training split")
    order = np.random.default_rng(seed).permutation(indices)
    n_validation = min(len(order) - 1, max(1, int(round(len(order) * fraction))))
    return np.sort(order[n_validation:]), np.sort(order[:n_validation])


def build_chunks(texts, tokenizer, max_length):
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 1:
        raise ValueError("No room for text tokens")
    chunks, owners = [], []
    for case, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty fictional transcript")
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not ids:
            raise ValueError("No tokens in fictional transcript")
        for start in range(0, len(ids), budget):
            sequence = tokenizer.build_inputs_with_special_tokens(ids[start:start + budget])
            if len(sequence) > max_length:
                raise ValueError("Chunk exceeded model token limit")
            chunks.append(sequence)
            owners.append(case)
    return chunks, np.asarray(owners, dtype=int)


def chunk_indices(owners, cases):
    return np.flatnonzero(np.isin(owners, cases))


def pool_predictions(predicted, owners, cases):
    predicted, owners = np.asarray(predicted), np.asarray(owners)
    if len(predicted) != len(owners) or not np.isfinite(predicted).all():
        raise ValueError("Invalid chunk predictions")
    result = []
    for case in cases:
        values = predicted[owners == case]
        if not len(values):
            raise ValueError("Missing chunks for a validation/test case")
        result.append(values.mean())
    return np.asarray(result)


def training_labels(target, owners, fit_chunks, fit_cases):
    """Derive label scaling from optimizer cases only, before touching held-out labels."""
    if not set(owners[fit_chunks]).issubset(set(fit_cases)):
        raise ValueError("A training chunk belongs to a held-out case")
    center, scale = float(target[fit_cases].mean()), float(target[fit_cases].std())
    scale = scale or 1.0
    return (target[owners[fit_chunks]] - center) / scale, center, scale


def _batch(chunks, indices, pad_id, labels=None):
    import torch
    selected = [chunks[int(i)] for i in indices]
    size = max(map(len, selected))
    ids = torch.full((len(selected), size), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(selected):
        ids[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        mask[i, :len(sequence)] = 1
    batch = dict(input_ids=ids, attention_mask=mask)
    if labels is not None:
        batch["labels"] = torch.tensor(labels, dtype=torch.float32)
    return batch


def _predict(model, chunks, indices, batch_size, pad_id):
    import torch
    model.eval()
    result = []
    with torch.no_grad():
        for offset in range(0, len(indices), batch_size):
            batch = _batch(chunks, indices[offset:offset + batch_size], pad_id)
            result.extend(model(**batch).logits.reshape(-1).cpu().numpy().tolist())
    return np.asarray(result)


def _new_model(training, seed):
    import torch
    from transformers import RobertaConfig, RobertaForSequenceClassification
    torch.manual_seed(seed)
    if training.backend == "tiny-random":
        config = RobertaConfig(vocab_size=TinyTokenizer.vocab_size, hidden_size=24,
                               num_hidden_layers=1, num_attention_heads=2, intermediate_size=48,
                               max_position_embeddings=training.max_length + 2,
                               num_labels=1, problem_type="regression")
        return RobertaForSequenceClassification(config)
    return RobertaForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL, revision=training.revision, num_labels=1, problem_type="regression",
        local_files_only=training.local_files_only, cache_dir=training.cache_dir,
        token=False, trust_remote_code=False,
    )


def evaluate_roberta(texts, y, settings, training=Training(), traits=TRAITS):
    import torch
    validate_training(training)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(texts), len(TRAITS)) or not np.isfinite(y).all():
        raise ValueError("Expected finite five-target fictional outcomes")
    if not traits or len(set(traits)) != len(traits) or any(t not in TRAITS for t in traits):
        raise ValueError("Unknown or repeated trait selection")
    if settings.pca_components is not None:
        raise ValueError("PCA applies to Ridge inputs, not RoBERTa fine-tuning")
    splits = outer_splits(len(texts), settings)
    if training.backend == "tiny-random":
        tokenizer = TinyTokenizer()
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            PRETRAINED_MODEL, revision=training.revision, local_files_only=training.local_files_only,
            cache_dir=training.cache_dir, token=False, trust_remote_code=False, use_fast=True)
    chunks, owners = build_chunks(texts, tokenizer, training.max_length)
    rows, visits, revisions = [], np.zeros((settings.repeats, len(texts)), dtype=int), set()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for number, (outer_train, test) in enumerate(splits):
        repeat, fold = divmod(number, settings.outer_folds)
        seed = settings.seed + repeat * 100 + fold
        fit, validation = split_training_cases(outer_train, training.val_fraction, seed)
        if set(fit) & set(validation) or (set(fit) | set(validation)) & set(test):
            raise ValueError("Case groups overlap")
        fit_chunks, val_chunks, test_chunks = [chunk_indices(owners, group) for group in (fit, validation, test)]
        visits[repeat, test] += 1
        for trait in traits:
            j = TRAITS.index(trait)
            print(f"RoBERTa {training.backend}: {trait}, repeat {repeat + 1}, fold {fold + 1}", flush=True)
            labels, center, scale = training_labels(y[:, j], owners, fit_chunks, fit)
            model = _new_model(training, seed)
            revision = getattr(model.config, "_commit_hash", None)
            if revision:
                revisions.add(revision)
            before = model.classifier.out_proj.weight.detach().clone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate,
                                         weight_decay=training.weight_decay)
            rng, steps = np.random.default_rng(seed), 0
            for _ in range(training.epochs):
                model.train()
                order = rng.permutation(len(fit_chunks))
                for offset in range(0, len(order), training.batch_size):
                    batch_positions = order[offset:offset + training.batch_size]
                    batch = _batch(chunks, fit_chunks[batch_positions], tokenizer.pad_token_id,
                                   labels=labels[batch_positions])
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    steps += 1
            updated = not torch.equal(before, model.classifier.out_proj.weight.detach())
            if not updated:
                raise ValueError("No regression-head parameter update was observed")
            test_scores = _predict(model, chunks, test_chunks, training.batch_size, tokenizer.pad_token_id) * scale + center
            predicted = pool_predictions(test_scores, owners[test_chunks], test)
            val_scores = _predict(model, chunks, val_chunks, training.batch_size, tokenizer.pad_token_id) * scale + center
            val_predicted = pool_predictions(val_scores, owners[val_chunks], validation)
            rows.append(dict(trait=trait, repeat=repeat, fold=fold, n_fit=len(outer_train), n_check=len(test),
                             n_optimizer_cases=len(fit), n_validation_cases=len(validation),
                             n_training_chunks=len(fit_chunks), n_test_chunks=len(test_chunks),
                             optimizer_steps=steps, regression_head_updated=updated,
                             validation_mae=float(np.abs(val_predicted - y[validation, j]).mean()),
                             **score_fold(y[outer_train, j], y[test, j], predicted)))
            del optimizer, model
    if not np.all(visits == 1):
        raise ValueError("Incomplete case-level cross-validation coverage")
    detail = pd.DataFrame(rows)
    config = asdict(training)
    config.pop("cache_dir")  # Do not export machine-specific cache paths.
    if training.backend == "tiny-random":
        config["revision"] = None
    config.update(model=PRETRAINED_MODEL if training.backend == "pretrained" else "tiny-random-RobertaForSequenceClassification",
                  model_revisions=sorted(revisions), pretrained=training.backend == "pretrained",
                  validation_usage="Fixed epochs; validation monitored after training, not used for tuning or checkpoint selection",
                  chunking="Non-overlapping token windows; no chunk truncation", total_chunks=len(chunks),
                  selected_traits=list(traits), **asdict(settings))
    diagnostics = pd.DataFrame([dict(n_cases=len(texts), total_chunks=len(chunks),
                                     max_chunk_tokens=max(map(len, chunks)), encoder_token_limit=training.max_length)])
    return summarize(detail), detail, config, diagnostics
