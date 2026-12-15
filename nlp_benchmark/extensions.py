"""New fictional companions for the numeric-export and summary-text workflows."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .feature_schema import LIWC_COLUMNS

EXTENSION_FILE = "fictional_numeric_features_and_summaries.csv"
EXTENSION_ORIGIN = "simulated_numeric_export_and_extractive_summary_v1"
EXTENSION_COLUMNS = ("ID", "Summary", *LIWC_COLUMNS)


def extractive_summary(text):
    """Keep six sentences from the invented template text; never inspect targets."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot summarize empty fictional text")
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:6])


def make_companions(frame, seed):
    rows = []
    for _, row in frame[["ID", "Transcript"]].iterrows():
        # Per-ID seeding makes alignment independent of row order. No labels used.
        number = int.from_bytes(sha256((str(seed) + row["ID"]).encode()).digest()[:8], "big")
        rng = np.random.default_rng(number)
        values = rng.uniform(0, 100, size=len(LIWC_COLUMNS))
        values[0] = len(row["Transcript"].split())
        rows.append(dict(zip(EXTENSION_COLUMNS,
                             [row["ID"], extractive_summary(row["Transcript"]), *values])))
    return pd.DataFrame(rows, columns=EXTENSION_COLUMNS)


def write_companions(directory, frame, seed):
    directory = Path(directory)
    path = directory / EXTENSION_FILE
    if path.exists():
        raise FileExistsError("Fictional companion file already exists")
    make_companions(frame, seed).to_csv(path, index=False, float_format="%.6f")
    return dict(origin=EXTENSION_ORIGIN, filename=EXTENSION_FILE,
                sha256=sha256(path.read_bytes()).hexdigest(),
                note="Random numeric placeholders in the LIWC export schema; not actual LIWC scores. "
                     "Summaries are local six-sentence extracts, not LLM-generated summaries.")


def load_companions(directory, frame, manifest):
    description = manifest.get("companions", {})
    if (description.get("origin") != EXTENSION_ORIGIN
            or description.get("filename") != EXTENSION_FILE):
        raise ValueError("Generate a new dataset with --extended for LIWC/summary methods")
    path = Path(directory) / EXTENSION_FILE
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != description.get("sha256"):
        raise ValueError("Fictional companion file is symlinked or its hash changed")
    other = pd.read_csv(path, dtype={"ID": str})
    if list(other.columns) != list(EXTENSION_COLUMNS):
        raise ValueError("Unexpected fictional numeric/summary schema")
    if other["ID"].isna().any() or other["ID"].duplicated().any() or set(other["ID"]) != set(frame["ID"]):
        raise ValueError("Companion cases do not match the unique fictional input cohort")
    if not other["Summary"].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("A fictional summary is missing or empty")
    numeric = other[list(LIWC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).to_numpy().any():
        raise ValueError("Invalid fictional numeric-export values")
    other[list(LIWC_COLUMNS)] = numeric
    aligned = other.set_index("ID").loc[frame["ID"]].reset_index()
    if aligned["ID"].tolist() != frame["ID"].tolist():
        raise ValueError("Fictional companion alignment failed")
    return aligned
