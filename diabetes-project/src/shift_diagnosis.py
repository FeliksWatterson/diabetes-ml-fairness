"""Descriptive RQ2-E01 diagnostics on source and *training* target covariates.

No shift mechanism is identified from marginal differences. Diagnostics do not
select an update or read test labels. Reuse domain_oof for density ratios.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.special import logit, rel_entr
from scipy.stats import wasserstein_distance
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline

from .study_data import FEATURES
from .utils import build_preprocessor

NUMERIC = ("age", "bmi")
FOLDS = 5
SMOOTH = 1e-6
CLIP = 1e-6


class InsufficientGroups(ValueError):
    """Five disjoint validation folds cannot be constructed."""


def _validate_frame(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or set(frame) != set(FEATURES):
        raise ValueError("Supply only the eight study predictors, without outcomes or identifiers")
    if frame.empty:
        raise ValueError("Both domains must have observations")
    for name in NUMERIC:
        values = frame[name].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite numeric predictor: {name}")


def _group_codes(groups, n):
    values = np.asarray(groups)
    if values.shape != (n,) or pd.isna(values).any():
        raise ValueError("One nonmissing household code per target row is required")
    return pd.factorize(values)[0]


def domain_folds(n_source, n_target, target_groups=None, seed=42):
    """Indices into source followed by target. Split each domain separately."""
    if min(n_source, n_target) < FOLDS:
        raise InsufficientGroups("Need at least five rows per domain")
    source_rows, target_rows = np.arange(n_source), np.arange(n_target)
    source_folds = KFold(FOLDS, shuffle=True, random_state=seed).split(source_rows)
    if target_groups is None:
        target_folds = KFold(FOLDS, shuffle=True, random_state=seed).split(target_rows)
    else:
        groups = _group_codes(target_groups, n_target)
        if np.unique(groups).size < FOLDS:
            raise InsufficientGroups("Need at least five target households")
        grouped = GroupKFold(FOLDS, shuffle=True, random_state=seed)
        target_folds = grouped.split(target_rows, groups=groups)
    for (sf, sv), (tf, tv) in zip(source_folds, target_folds, strict=True):
        yield np.r_[sf, tf + n_source], np.r_[sv, tv + n_source]


def domain_oof(source_X, target_X, *, target_groups=None, seed=42, exclude_race=False):
    """Return out-of-fold P(target | X) and fold-specific train Ns/Nt per row.

    Each array follows source rows then target rows. Fit imputation, scaling,
    encoding and the unweighted logistic model entirely inside each training fold.
    """
    _validate_frame(source_X)
    _validate_frame(target_X)
    ns, nt = len(source_X), len(target_X)
    if isinstance(target_groups, pd.Series) and not target_groups.index.equals(target_X.index):
        raise ValueError("Household codes are not aligned with target rows")
    if "hhid14" in target_X.index.names:
        household = target_X.index.get_level_values("hhid14")
        if target_groups is not None and not np.array_equal(
                _group_codes(target_groups, nt), _group_codes(household, nt)):
            raise ValueError("Provided groups disagree with hhid14")
        target_groups = household
    features = [c for c in FEATURES if not (exclude_race and c == "race_ethnicity")]
    X = pd.concat([source_X[features], target_X[features]], ignore_index=True)
    membership = np.r_[np.zeros(ns, dtype=int), np.ones(nt, dtype=int)]
    scores = np.full(ns + nt, np.nan)
    prior_ratio = np.full(ns + nt, np.nan)
    for train, valid in domain_folds(ns, nt, target_groups, seed):
        prep = build_preprocessor(scale_numeric=True)
        prep.transformers = [(name, step, [c for c in cols if c in features])
                             for name, step, cols in prep.transformers]
        # A constant zero column carries no information if all fold values are missing.
        prep.set_params(numeric__imputer__keep_empty_features=True,
                        categorical__imputer__keep_empty_features=True)
        model = make_pipeline(prep, LogisticRegression(C=1.0, max_iter=2000, random_state=seed))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(X.iloc[train], membership[train])
            except ConvergenceWarning as exc:
                raise RuntimeError("Domain classifier did not converge") from exc
        scores[valid] = model.predict_proba(X.iloc[valid])[:, 1]
        fit_source, fit_target = np.bincount(membership[train])
        prior_ratio[valid] = fit_source / fit_target
    if not np.isfinite(scores).all() or not np.isfinite(prior_ratio).all():
        raise RuntimeError("Incomplete domain predictions")
    return scores, prior_ratio


def _js(left, right):
    """Jensen-Shannon divergence in bits. Inputs are counts including missing."""
    a, b = (np.asarray(counts, float) + SMOOTH for counts in (left, right))
    a, b = a / a.sum(), b / b.sum()
    middle = (a + b) / 2
    divergence = (rel_entr(a, middle).sum() + rel_entr(b, middle).sum()) / (2 * np.log(2))
    return float(np.clip(divergence, 0., 1.))


def _smd(delta, pooled_variance):
    if pooled_variance > 0:
        return delta / np.sqrt(pooled_variance), "ok"
    return (0., "identical_constant") if delta == 0 else (np.nan, "zero_variance")


def _numeric(source, target, add):
    # Right-closed bins with source decile cut points. A constant reference
    # needs distinct below/equal/above bins so shifts in either direction show.
    a, b = (x.dropna().to_numpy(dtype=float) for x in (source, target))
    cuts = np.unique(np.quantile(a, np.arange(1, 10) / 10)) if len(a) else np.array([])
    if len(a) and np.ptp(a) == 0:
        cuts = np.array([np.nextafter(a[0], -np.inf), a[0]])

    def counts(x, n):
        bins = np.searchsorted(cuts, x, side="left")
        return np.r_[np.bincount(bins, minlength=len(cuts) + 1), n - len(x)]

    add("js", _js(counts(a, len(source)), counts(b, len(target))))
    for tag, x in [("source", a), ("target", b)]:
        if len(x):
            add(f"mean_{tag}", x.mean())
            add(f"sd_{tag}", x.std(ddof=1) if len(x) > 1 else np.nan,
                status="ok" if len(x) > 1 else "too_few_observed")
            for q, v in zip((5, 25, 50, 75, 95), np.percentile(x, [5, 25, 50, 75, 95]), strict=True):
                add(f"q{q:02d}_{tag}", v)
    if min(len(a), len(b)) == 0:
        for metric in ("smd", "ks", "wasserstein"):
            add(metric, np.nan, status="no_observed_values")
        return
    if min(len(a), len(b)) < 2:
        add("smd", np.nan, status="too_few_observed")
    else:
        value, status = _smd(b.mean() - a.mean(), (a.var(ddof=1) + b.var(ddof=1)) / 2)
        add("smd", value, status=status)
    grid = np.union1d(a, b)
    fa, fb = (np.searchsorted(np.sort(x), grid, side="right") / len(x) for x in (a, b))
    add("ks", np.max(np.abs(fb - fa)))
    add("wasserstein", wasserstein_distance(a, b))


def _categorical(source, target, add):
    # Missingness enters JS, but indicator SMDs condition on observed levels.
    codes, levels = pd.factorize(pd.concat([source, target], ignore_index=True))
    a, b = (np.bincount(c + 1, minlength=len(levels) + 1)
            for c in (codes[:len(source)], codes[len(source):]))
    add("js", _js(a, b))
    na, nb = a[1:].sum(), b[1:].sum()
    for i, level in enumerate(levels, start=1):
        if not na or not nb:
            add("smd", np.nan, str(level), "no_observed_values")
            continue
        pa, pb = a[i] / na, b[i] / nb
        value, status = _smd(pb - pa, (pa * (1 - pa) + pb * (1 - pb)) / 2)
        add("smd", value, str(level), status)
    add("unseen_target_fraction", b[1:][a[1:] == 0].sum() / nb if nb else np.nan,
        status="ok" if nb else "no_observed_values")


def _vector(values, size, *, binary=False):
    data = np.asarray(values, dtype=float)
    if data.shape != (size,) or not np.isfinite(data).all() or (data < 0).any() or (data > 1).any():
        raise ValueError("Expected a finite 1D vector in [0, 1] matching the supplied sample")
    if binary and not np.isin(data, [0, 1]).all():
        raise ValueError("Only binary outcome labels are allowed")
    return data


def diagnose(source_X, target_X, source_p, target_p, *, source_y=None, labeled_y=None,
             target_groups=None, seed=42):
    """Describe target minus source. Supply only the n released labels as labeled_y.

    Covariates and model predictions may cover all of target-train. No target
    prevalence is calculated at n=0. Score summaries use raw p and clipped logits.
    """
    _validate_frame(source_X)
    _validate_frame(target_X)
    ns, nt = len(source_X), len(target_X)
    ps, pt = _vector(source_p, ns), _vector(target_p, nt)
    ys = _vector(source_y, ns, binary=True) if source_y is not None else None
    n = 0 if labeled_y is None else len(labeled_y)
    if n > nt:
        raise ValueError("Label count exceeds the target training population")
    yt = _vector(labeled_y, n, binary=True) if n else None
    rows = []

    def collect(name):
        def add(metric, value, level="", status="ok"):
            rows.append(dict(variable=name, metric=metric, value=value, level=level, status=status))
        return add

    for variable in FEATURES:
        a, b = source_X[variable], target_X[variable]
        add = collect(variable)
        ms, mt = a.isna().mean(), b.isna().mean()
        add("missing_source", ms)
        add("missing_target", mt)
        add("missing_delta", mt - ms)
        (_numeric if variable in NUMERIC else _categorical)(a, b, add)
    _numeric(pd.Series(ps), pd.Series(pt), collect("probability"))
    _numeric(pd.Series(logit(np.clip(ps, CLIP, 1 - CLIP))),
             pd.Series(logit(np.clip(pt, CLIP, 1 - CLIP))), collect("logit"))
    add = collect("domain")
    try:
        scores, _ = domain_oof(source_X, target_X, target_groups=target_groups, seed=seed)
    except InsufficientGroups:
        add("domain_auc", np.nan, status="insufficient_groups")
    except RuntimeError:
        add("domain_auc", np.nan, status="domain_fit_failed")
    else:
        add("domain_auc", roc_auc_score(np.r_[np.zeros(ns), np.ones(nt)], scores))
    add = collect("outcome")
    add("n_labeled", n)
    if ys is not None:
        add("prevalence_source", ys.mean())
    if yt is not None:
        add("prevalence_target", yt.mean())
        if ys is not None:
            add("prevalence_delta", yt.mean() - ys.mean())
    return pd.DataFrame(rows)
