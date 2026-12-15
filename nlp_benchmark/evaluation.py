"""Repeated nested Ridge CV adapted from the reviewed Arm 2 workflow."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TRAITS

ALPHAS = tuple(10.0 ** p for p in range(-3, 4))


@dataclass(frozen=True)
class Settings:
    outer_folds: int = 5
    repeats: int = 1  # Quick demo; the reviewed source used ten repeats.
    inner_folds: int = 3
    seed: int = 42
    pca_components: int = None


def pipeline(components, seed):
    steps = [("scaler", StandardScaler())]
    if components is not None:
        steps.append(("pca", PCA(n_components=components, random_state=seed)))
    return Pipeline([*steps, ("model", Ridge())])


def classification_scores(y_train, y_check, predicted):
    threshold = float(np.median(y_train))
    labels = (y_check >= threshold).astype(int)
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan
    return (float(roc_auc_score(labels, predicted)),
            float(f1_score(labels, predicted >= threshold, zero_division=0)))


def validate_settings(settings, n):
    values = (settings.outer_folds, settings.inner_folds, settings.repeats)
    if any(type(v) is not int for v in values) or min(values) < 1:
        raise ValueError("Fold counts and repeats must be positive integers")
    if settings.outer_folds < 2 or settings.inner_folds < 2 or n // settings.outer_folds < 2:
        raise ValueError("Each outer validation fold needs at least two cases")
    smallest_outer = n - int(np.ceil(n / settings.outer_folds))
    if smallest_outer // settings.inner_folds < 2:
        raise ValueError("Each inner validation fold needs at least two cases for R2 tuning")
    pca = settings.pca_components
    if pca is not None and (type(pca) is not int or pca < 1):
        raise ValueError("PCA components must be a positive integer")


def outer_splits(n, settings):
    validate_settings(settings, n)
    return list(RepeatedKFold(n_splits=settings.outer_folds, n_repeats=settings.repeats,
                             random_state=settings.seed).split(np.arange(n)))


def score_fold(y_train, truth, predicted):
    """Shared participant-level diagnostics; no target values enter prediction."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid participant predictions")
    base = np.full(len(truth), np.mean(y_train))
    correlation = (float(np.corrcoef(truth, predicted)[0, 1])
                   if np.ptp(truth) > 0 and np.ptp(predicted) > 0 else np.nan)
    auc, f1 = classification_scores(y_train, truth, predicted)
    return dict(model_mae=float(mean_absolute_error(truth, predicted)),
                baseline_mae=float(mean_absolute_error(truth, base)),
                model_r2=float(r2_score(truth, predicted)), baseline_r2=float(r2_score(truth, base)),
                pearson_r=correlation, auc=auc, f1=f1)


def summarize(detail):
    metrics = ["model_mae", "baseline_mae", "model_r2", "baseline_r2", "pearson_r", "auc", "f1"]
    summary = detail.groupby("trait")[metrics].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def evaluate(x, y, settings=Settings()):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or y.shape != (len(x), len(TRAITS))
            or x.shape[1] == 0 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite embedding and five-target matrices")
    validate_settings(settings, len(x))
    splits = outer_splits(len(x), settings)
    visits = np.zeros((settings.repeats, len(x)), dtype=int)
    rows = []
    for number, (fit, check) in enumerate(splits):
        repeat, fold = divmod(number, settings.outer_folds)
        assert not set(fit) & set(check)
        visits[repeat, check] += 1
        inner = list(RepeatedKFold(n_splits=settings.inner_folds, n_repeats=1,
                                  random_state=settings.seed).split(x[fit]))
        if settings.pca_components is not None:
            maximum = min(x.shape[1], min(len(indices) for indices, _ in inner))
            if settings.pca_components > maximum:
                raise ValueError("PCA components exceed an inner training fold's dimensions")
        for j, trait in enumerate(TRAITS):
            target, truth = y[fit, j], y[check, j]
            search = GridSearchCV(pipeline(settings.pca_components, settings.seed),
                                  {"model__alpha": ALPHAS}, scoring="r2", cv=inner,
                                  n_jobs=1, error_score="raise", refit=True)
            search.fit(x[fit], target)
            predicted = search.predict(x[check])
            if not np.isfinite(predicted).all():
                raise ValueError("Nonfinite outer validation predictions")
            rows.append(dict(trait=trait, repeat=repeat, fold=fold, n_fit=len(fit), n_check=len(check),
                             **score_fold(target, truth, predicted),
                             best_alpha=float(search.best_params_["model__alpha"])))
    assert np.all(visits == 1), "Every case must be validated exactly once per repeat"
    detail = pd.DataFrame(rows)
    return summarize(detail), detail, asdict(settings)
