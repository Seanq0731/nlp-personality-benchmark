"""Text helpers adapted from reviewed Arm 2 source; no data access at import."""
from __future__ import annotations
import re
from typing import Any
import numpy as np
import pandas as pd
SentenceTransformer = Any

def split_sentences(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]

def token_count(encoder: SentenceTransformer, text: str) -> int:
    """
    Count tokens without triggering HuggingFace's model_max_length warning.
    Full transcripts are often longer than 256 tokens; that is expected and is
    why we chunk before encoding.
    """
    tokenizer = encoder.tokenizer
    old_max = getattr(tokenizer, "model_max_length", None)
    try:
        tokenizer.model_max_length = int(1e9)
        return len(tokenizer.encode(text, add_special_tokens=True))
    finally:
        if old_max is not None:
            tokenizer.model_max_length = old_max

def split_long_chunk_by_tokens(
    encoder: SentenceTransformer,
    text: str,
    max_seq_len: int,
) -> list[str]:
    # Reserve room for special tokens that the tokenizer adds around each chunk.
    tokenizer = encoder.tokenizer
    special = tokenizer.num_special_tokens_to_add(pair=False) if hasattr(tokenizer, "num_special_tokens_to_add") else 2
    token_budget = max(1, max_seq_len - special)
    tokenizer = encoder.tokenizer
    old_max = getattr(tokenizer, "model_max_length", None)
    try:
        tokenizer.model_max_length = int(1e9)
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    finally:
        if old_max is not None:
            tokenizer.model_max_length = old_max

    pieces: list[str] = []
    for start in range(0, len(token_ids), token_budget):
        piece_ids = token_ids[start : start + token_budget]
        piece = tokenizer.decode(
            piece_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if piece:
            pieces.append(piece)

    return pieces

def chunk_text_for_encoder(
    text: str,
    encoder: SentenceTransformer,
    max_seq_len: int | None,
) -> list[str]:
    sentence_chunks = split_sentences(text)
    if not sentence_chunks:
        return []
    if max_seq_len is None or not hasattr(encoder, "tokenizer"):
        return sentence_chunks

    chunks: list[str] = []
    current = ""

    for sentence in sentence_chunks:
        if token_count(encoder, sentence) > max_seq_len:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_long_chunk_by_tokens(encoder, sentence, max_seq_len))
            continue

        candidate = sentence if not current else f"{current} {sentence}"
        if token_count(encoder, candidate) <= max_seq_len:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    # Final safety pass: never hand the encoder a chunk over max_seq_len.
    safe_chunks: list[str] = []
    for chunk in chunks:
        if token_count(encoder, chunk) <= max_seq_len:
            safe_chunks.append(chunk)
        else:
            safe_chunks.extend(split_long_chunk_by_tokens(encoder, chunk, max_seq_len))
    return safe_chunks

def pool_embeddings(chunk_embeddings: np.ndarray, pooling: str) -> np.ndarray:
    if chunk_embeddings.size == 0:
        raise ValueError("Empty chunk embeddings; transcript may be blank.")
    if pooling == "mean":
        return np.mean(chunk_embeddings, axis=0)
    if pooling == "max":
        return np.max(chunk_embeddings, axis=0)
    raise ValueError(f"Unknown pooling='{pooling}'. Use 'mean' or 'max'.")


def encode_documents(texts, encoder, pooling="mean"):
    """One frozen vector per fictional case; save only aggregate length diagnostics."""
    maximum = getattr(encoder, "max_seq_length", None)
    if type(maximum) is not int or maximum < 4:
        raise ValueError("The encoder needs a finite token limit of at least four")
    vectors, lengths = [], []
    for text in texts:
        chunks = chunk_text_for_encoder(text, encoder, maximum)
        if not chunks:
            raise ValueError("Empty fictional text")
        sizes = [token_count(encoder, chunk) for chunk in chunks]
        if max(sizes) > maximum:
            raise ValueError("Re-tokenized chunk exceeds encoder limit; refusing silent truncation")
        embeddings = np.asarray(encoder.encode(chunks, convert_to_numpy=True,
                                               show_progress_bar=False), dtype=float)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks) or not np.isfinite(embeddings).all():
            raise ValueError("Invalid encoder output")
        vectors.append(pool_embeddings(embeddings, pooling))
        lengths.append((len(chunks), max(sizes)))
    matrix = np.vstack(vectors)
    counts = np.asarray(lengths)
    report = pd.DataFrame([dict(n_cases=len(texts), embedding_dimensions=matrix.shape[1],
                                total_chunks=int(counts[:, 0].sum()),
                                min_chunks_per_case=int(counts[:, 0].min()),
                                max_chunks_per_case=int(counts[:, 0].max()),
                                max_chunk_tokens=int(counts[:, 1].max()), encoder_token_limit=maximum)])
    return matrix, report
