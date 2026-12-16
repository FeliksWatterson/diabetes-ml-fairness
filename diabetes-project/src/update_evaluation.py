"""Outcome-blind label draws and retrospective scoring, separate from model selection."""
import hashlib
import numpy as np
import pandas as pd


def label_indices(size, n, domain_index, repetition, seed=42):
    """Same permutation for all budgets and models. No y argument."""
    if not all(isinstance(v, (int, np.integer)) and v >= 0 for v in (size, n, domain_index, repetition, seed)):
        raise ValueError("Expected nonnegative integer sizes and seed components")
    if n > size:
        raise ValueError("Budget exceeds available population")
    rng = np.random.default_rng(np.random.SeedSequence([seed, domain_index, repetition]))
    return rng.permutation(size)[:n]


def sample_summary(indices, labels, groups=None):
    """Labels MUST already be restricted to the requested subset in draw order."""
    indices, y = np.asarray(indices), np.asarray(labels)
    if (indices.ndim != 1 or len(indices) != len(np.unique(indices)) or y.shape != indices.shape
            or not np.isin(y, [0, 1]).all() or (indices < 0).any() or (indices.size and indices.dtype.kind not in "iu")):
        raise ValueError("Invalid released sample")
    if groups is not None and (np.shape(groups) != y.shape or pd.isna(groups).any()):
        raise ValueError("Invalid household codes")
    return dict(sample_hash=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
                n_labels=len(y), n_positive=int(y.sum()), n_negative=len(y) - int(y.sum()),
                households=None if groups is None else len(pd.unique(np.asarray(groups))))


def hindsight(losses, selected):
    """Only pass available candidates sharing the same information set.
    Separate post-selection evaluation for supervised candidates, never an input to select().
    """
    if selected not in losses or not set(losses) <= {"M0", "M1", "M2", "M3"}:
        raise ValueError("Supply only peer candidates, including the selected method")
    if not all(np.isfinite(loss) and loss >= 0 for loss in losses.values()):
        raise ValueError("Invalid loss")
    best = min(losses.values())
    return dict(oracle_loss=best, regret=losses[selected] - best,
                agreement=bool(losses[selected] - best <= 1e-12))
