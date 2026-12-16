"""Fixed-prediction validation. Resample units, not rows, when households are supplied."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

METRICS = ["auroc", "o_e", "calibration_intercept", "calibration_slope",
           "brier", "log_loss", "average_precision", "abs_log_oe", "abs_intercept", "abs_slope_error"]


def bootstrap_counts(units, repetitions, seed):
    codes, levels = pd.factorize(units)
    if len(levels) == 0 or (codes < 0).any():
        raise ValueError("Missing bootstrap unit")
    rng = np.random.default_rng(seed)
    # Row zero denotes the point estimate. All models on this test get the same matrix.
    count = np.ones((repetitions + 1, len(codes)), dtype=np.int32)
    for row in count[1:]:
        draw = rng.integers(len(levels), size=len(levels))
        row[:] = np.bincount(draw, minlength=len(levels))[codes]
    return count


def calibration_slope(z, y, w, offset, max_iter=60):
    """Free intercept + slope, unpenalized Newton score, with separation check."""
    pos, neg = z[(w > 0) & (y == 1)], z[(w > 0) & (y == 0)]
    if not len(pos) or not len(neg) or pos.min() >= neg.max() or neg.min() >= pos.max():
        return np.nan
    a, b = offset, 1.
    for _ in range(max_iter):
        p = expit(a + b * z)
        residual = w * (y - p)
        s0, s1 = residual.sum(), residual @ z
        v = w * p * (1 - p)
        v0, v1, v2 = v.sum(), v @ z, v @ (z * z)
        det = v0 * v2 - v1 * v1
        if det <= 1e-14 or not np.isfinite(det):
            return np.nan
        if max(abs(s0), abs(s1)) < 1e-8:
            return b
        da, db = (v2 * s0 - v1 * s1) / det, (v0 * s1 - v1 * s0) / det
        # Limit large steps in logit space on difficult samples.
        scale = max(1., abs(da + db * z.min()) / 4., abs(da + db * z.max()) / 4.)
        a, b = a + da / scale, b + db / scale
    return np.nan


def evaluate(y, probability, counts, clip=1e-6):
    """Rows: point, then replicates. Weighted rank statistics group identical scores."""
    y, p = np.asarray(y, float), np.asarray(probability, float)
    if y.shape != p.shape or y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary outcome or shape")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probability")
    q = np.clip(p, clip, 1 - clip)
    z = logit(q)
    losses = -(y * np.log(q) + (1 - y) * np.log1p(-q))
    errors = (y - p) ** 2
    rank = np.unique(-p, return_inverse=True)[1]
    groups = rank.max() + 1
    out = np.full((len(counts), len(METRICS)), np.nan)
    for i, row in enumerate(counts):
        w = row.astype(float, copy=False)
        total, events = w.sum(), w @ y
        if events == 0 or events == total:
            continue
        # Descending score groups: U counts higher positives + half of ties for each negative.
        tp = np.bincount(rank, weights=w * y, minlength=groups)
        fp = np.bincount(rank, weights=w * (1 - y), minlength=groups)
        cum = tp.cumsum()
        auc = fp @ (cum - 0.5 * tp) / (events * (total - events))
        ap = tp @ (cum / np.maximum(cum + fp.cumsum(), 1)) / events
        expected = w @ p
        oe = events / expected if expected > 0 else np.nan
        offset = brentq(lambda a: w @ (expit(a + z) - y), -60, 60)
        slope = calibration_slope(z, y, w, offset)
        out[i] = [auc, oe, offset, slope, w @ errors / total, w @ losses / total, ap,
                  abs(np.log(oe)), abs(offset), abs(slope - 1)]
    return out


def summarize(draws, confidence, minimum=950):
    alpha = (1 - confidence) / 2
    for metric, values in zip(METRICS, draws.T, strict=True):
        finite = values[1:][np.isfinite(values[1:])]
        if not np.isfinite(values[0]) or len(finite) < minimum:
            raise ValueError(f"{metric}: invalid point or insufficient valid draws ({len(finite)})")
        low, high = np.quantile(finite, [alpha, 1 - alpha])
        yield dict(metric=metric, estimate=values[0], ci_low=low, ci_high=high,
                   boot_valid=len(finite), boot_invalid=len(values) - 1 - len(finite))
