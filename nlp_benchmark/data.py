"""Independent fictional generator and a strict local demonstration loader."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

TRAITS = ("TBFI_E", "TBFI_A", "TBFI_C", "TBFI_N", "TBFI_O")
COLUMNS = ("ID", "Transcript", *TRAITS)
FILENAME = "fictional_interviews.csv"
ORIGIN = "independently_generated_fictional_portfolio_v1"

# Handwritten examples, not adaptations of participant material or lab statistics.
PHRASES = (
    ("I usually choose quiet solo activities after work.",
     "I enjoy both quiet evenings and occasional group activities.",
     "I often invite a group of friends to join a lively activity."),
    ("In group decisions I tend to defend my preferred approach firmly.",
     "I balance my own preferences with the preferences of the group.",
     "I usually look for compromises and offer to help other people."),
    ("I often start tasks spontaneously and leave plans flexible.",
     "I make a few plans but sometimes change them at short notice.",
     "I keep a calendar, prepare ahead, and finish tasks before deadlines."),
    ("Unexpected everyday delays rarely bother me for long.",
     "Everyday setbacks sometimes distract me, but I usually move on.",
     "Unexpected delays tend to leave me worried or frustrated for a while."),
    ("I generally choose familiar hobbies and well-known routines.",
     "I combine familiar hobbies with an occasional new experience.",
     "I like unfamiliar workshops, creative ideas, and learning new subjects."),
)


def generate(destination, n=80, seed=42, extended=False):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Choose a new synthetic-data directory; nothing overwritten")
    if not isinstance(n, int) or isinstance(n, bool) or n < 20:
        raise ValueError("Generate at least 20 fictional cases")
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        levels = rng.integers(0, 3, size=5)
        order = rng.permutation(5)
        statements = [PHRASES[j][levels[j]] for j in order]
        # Some deliberately longer invented inputs exercise text chunking.
        filler = ("This imagined week included a walk, a library visit, and a cooking project. "
                  "The schedule and setting in this account are invented. ")
        text = "Fictional portfolio scenario. " + " ".join(statements)
        text += " " + filler * (12 if i % 11 == 0 else 1)
        scores = np.clip(25 + 25 * levels + rng.normal(0, 4, size=5), 0, 100)
        rows.append(dict(zip(COLUMNS, [f"DEMO_{i:04d}", text, *scores])))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    destination.mkdir(parents=True)
    path = destination / FILENAME
    frame.to_csv(path, index=False, float_format="%.6f")
    manifest = {
        "origin": ORIGIN, "seed": seed, "n": n,
        "filename": FILENAME, "columns": list(COLUMNS),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "label_scale": "Fictional 0-100 values, not scored questionnaire responses",
    }
    if extended:
        from .extensions import write_companions
        manifest["companions"] = write_companions(destination, frame, seed)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination


def validate_frame(frame):
    if list(frame.columns) != list(COLUMNS) or len(frame) < 20:
        raise ValueError("Unexpected fictional-data schema or fewer than 20 cases")
    ids = frame["ID"]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(
        lambda value: isinstance(value, str) and re.fullmatch(r"DEMO_\d{4,}", value) is not None
    ).all():
        raise ValueError("Expected unique, nonempty fictional case IDs")
    if not frame["Transcript"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("A fictional transcript is missing or empty")
    numeric = frame[list(TRAITS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all() or ((numeric < 0) | (numeric > 100)).to_numpy().any():
        raise ValueError("Fictional target scores must be finite values between 0 and 100")
    result = frame.copy()
    result[list(TRAITS)] = numeric
    return result


def load(directory):
    directory = Path(directory)
    path, marker = directory / FILENAME, directory / "manifest.json"
    if directory.is_symlink() or path.is_symlink() or marker.is_symlink():
        raise ValueError("Symlinked demonstration inputs are not supported")
    manifest = json.loads(marker.read_text())
    if (manifest.get("origin") != ORIGIN or manifest.get("filename") != FILENAME
            or manifest.get("columns") != list(COLUMNS)):
        raise ValueError("Use the inputs produced by this project's fictional generator")
    if sha256(path.read_bytes()).hexdigest() != manifest.get("sha256"):
        raise ValueError("Fictional input hash differs from its generator manifest")
    frame = validate_frame(pd.read_csv(path, dtype={"ID": str}))
    if len(frame) != manifest.get("n"):
        raise ValueError("Fictional row count differs from its manifest")
    return frame, manifest
