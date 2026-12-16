"""RQ4 methods. Fit on unlabeled target-train only, score on a separate test later.

Prior anchoring needs an explicitly sourced aggregate. Saerens et al. (2002)
assume calibrated source probabilities and invariant class conditionals. IW
assumes common support and invariant outcome conditional on the predictors.
Unavailable fits cannot silently turn into a different method.
"""
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from .rq1 import make_pipeline
from .rq1_metrics import METRICS, evaluate
from .shift_diagnosis import domain_oof
from .study_data import FEATURES

EPS = 1e-6
PREVALENCE_FACTORS = (0.8, 0.9, 1.0, 1.1, 1.2)
WEIGHT_BOUNDS = (0.05, 20.0)


def _probabilities(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a nonempty vector of finite probabilities in [0, 1]")
    return p


def _logits(values):
    return logit(np.clip(_probabilities(values), EPS, 1 - EPS))


def _features(frame):
    if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique
            or set(frame.columns) != set(FEATURES)):
        raise ValueError("Supply exactly eight covariates, without labels or identifiers")
    return frame[FEATURES]


@dataclass
class ZeroLabelFit:
    method: str
    diagnostics: dict
    reason: str = ""
    offset: float | None = None
    pipeline: Pipeline | None = None
    weights: np.ndarray | None = None

    @property
    def status(self):
        return "unavailable" if self.reason else "ok"

    def predict(self, values):
        """Supply raw M0 probabilities for a prior update, or eight features for IW."""
        if self.reason:
            raise RuntimeError(f"{self.method} unavailable: {self.reason}")
        if self.pipeline is not None:
            return _probabilities(self.pipeline.predict_proba(_features(values))[:, 1])
        return expit(_logits(values) + self.offset)


def fit_pi(target_train_p, prevalence, *, provenance, factor=1.0):
    """Anchor the mean prediction on target-train. Never infer the prior from test."""
    if provenance not in {"external", "oracle_train"}:
        raise ValueError("Specify 'external' or explicitly simulated 'oracle_train'")
    if factor not in PREVALENCE_FACTORS:
        raise ValueError("Use a prespecified relative prevalence factor")
    if not np.isscalar(prevalence) or not 0 < prevalence < 1:
        raise ValueError("Expected one prevalence strictly between zero and one")
    z = _logits(target_train_p)
    prior = float(np.clip(prevalence * factor, EPS, 1 - EPS))
    offset = brentq(lambda a: expit(z + a).mean() - prior, -60, 60, xtol=1e-13)
    diagnostics = dict(provenance=provenance, prevalence=float(prevalence), factor=float(factor),
                       estimated_prevalence=prior, clipped=bool(prior != prevalence * factor),
                       achieved_mean=float(expit(z + offset).mean()), n_target_train=len(z))
    return ZeroLabelFit("U0-pi", diagnostics, offset=offset)


def source_calibration(source_heldout_y, source_heldout_p):
    """Source-only diagnostic from held-out or OOF predictions. Does not refit M0."""
    p = _probabilities(source_heldout_p)
    values = evaluate(source_heldout_y, p, np.ones((1, len(p))), EPS)[0]
    return {name: float(value) if np.isfinite(value) else None
            for name, value in zip(METRICS[:6], values[:6], strict=True)}


def fit_em(target_train_p, source_prior, *, tol=1e-8, max_iter=1000):
    """Binary EM, starting at the source prior. No target labels or external prior."""
    if not np.isscalar(source_prior) or not 0 <= source_prior <= 1:
        raise ValueError("Expected one source prevalence in [0, 1]")
    if not np.isfinite(tol) or not 0 < tol < 1 or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("Invalid EM tolerance or iteration cap")
    z = _logits(target_train_p)
    diag = dict(source_prior=float(source_prior), converged=False, iterations=0,
                estimated_prevalence=None, tol=tol, max_iter=max_iter, n_target_train=len(z))
    if source_prior in (0, 1):
        return ZeroLabelFit("U0-EM", diag, "single_class_source")
    if np.ptp(z) <= 1e-12:
        return ZeroLabelFit("U0-EM", diag, "constant_scores")
    # Relative class likelihood from Bayes' rule. The mixture log likelihood is
    # concave. Its derivatives at 0 and 1 detect a maximum on the boundary.
    relative_log_likelihood = z - logit(source_prior)
    if np.expm1(relative_log_likelihood).mean() <= 0:
        diag["estimated_prevalence"] = 0.
        return ZeroLabelFit("U0-EM", diag, "boundary_solution")
    if np.expm1(-relative_log_likelihood).mean() <= 0:
        diag["estimated_prevalence"] = 1.
        return ZeroLabelFit("U0-EM", diag, "boundary_solution")
    current = float(source_prior)
    for step in range(1, max_iter + 1):
        updated = float(expit(relative_log_likelihood + logit(current)).mean())
        change = abs(updated - current)
        diag.update(iterations=step, estimated_prevalence=updated, last_change=change)
        if not EPS < updated < 1 - EPS:
            return ZeroLabelFit("U0-EM", diag, "boundary_solution")
        if change <= tol:
            diag["converged"] = True
            return ZeroLabelFit("U0-EM", diag, offset=float(logit(updated) - logit(source_prior)))
        current = updated
    return ZeroLabelFit("U0-EM", diag, "iteration_limit")


def _overlap(source, target, columns):
    """Necessary marginal checks only. Passing them does not establish joint support."""
    unsupported = []
    diagnostics = {}
    for col in columns:
        a, b = source[col].dropna(), target[col].dropna()
        if a.empty or b.empty:
            unsupported.append(col)
            continue
        if col in ("age", "bmi"):
            outside = ~b.between(a.min(), a.max())
            diagnostics[f"outside_range_{col}"] = float(outside.mean())
            if outside.all():
                unsupported.append(col)
        else:
            unseen = ~b.isin(a.unique())
            diagnostics[f"novel_fraction_{col}"] = float(unseen.mean())
            if unseen.any():
                unsupported.append(col)
    diagnostics["unsupported_features"] = ",".join(unsupported)
    diagnostics["support_check_passed"] = not unsupported
    return diagnostics


def importance_weights(domain_p, sampling_ratio):
    """Convert cross-fitted P(target | x) on source rows to mean-one weights."""
    p = np.clip(_probabilities(domain_p), EPS, 1 - EPS)
    ratio = np.asarray(sampling_ratio, dtype=float)
    if ratio.shape != p.shape or not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("One positive training-fold n_source/n_target ratio per source row required")
    raw = p / (1 - p) * ratio
    clipped = np.clip(raw, *WEIGHT_BOUNDS)
    w = clipped / clipped.mean()
    ess = float(w.sum() ** 2 / (w @ w))
    return w, dict(ess=ess, ess_fraction=ess / len(w), raw_min=float(raw.min()),
                   raw_max=float(raw.max()), weight_min=float(w.min()), weight_max=float(w.max()),
                   weight_mean=float(w.mean()), clipped_fraction=float((clipped != raw).mean()),
                   weight_p99=float(np.quantile(w, .99)))


def fit_iw(source_X, source_y, target_X, config, model, *, target_groups=None,
           exclude_race=False, seed=42):
    """Refit the unchanged eight-feature outcome model using estimated density ratios.

    The reduced sensitivity variant excludes race only in the domain classifier.
    Its ratios refer to a different feature space and cannot restore LOGO support.
    """
    source, target = _features(source_X), _features(target_X)
    if isinstance(source_y, pd.Series) and not source_y.index.equals(source.index):
        raise ValueError("Source labels are misaligned")
    y = np.asarray(source_y, dtype=float)
    if y.shape != (len(source),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid source outcomes")
    if target_groups is None and "hhid14" in target.index.names:
        target_groups = target.index.get_level_values("hhid14")
    if target_groups is not None:
        if isinstance(target_groups, pd.Series) and not target_groups.index.equals(target.index):
            raise ValueError("Target groups are misaligned")
        if np.shape(target_groups) != (len(target),) or pd.isna(target_groups).any():
            raise ValueError("One nonmissing household required per target row")
    method = "U0-IW-no-race" if exclude_race else "U0-IW"
    columns = [c for c in FEATURES if not (exclude_race and c == "race_ethnicity")]
    diag = dict(n_source=len(source), n_target_train=len(target), exclude_race=exclude_race,
                seed=seed, ess=None, ess_fraction=None, domain_auroc=None,
                **_overlap(source, target, columns))
    if np.unique(y).size < 2:
        return ZeroLabelFit(method, diag, "single_class_source")
    n_units = len(target) if target_groups is None else len(pd.unique(np.asarray(target_groups)))
    if min(len(source), n_units) < 5:
        return ZeroLabelFit(method, diag, "insufficient_units")
    if not diag["support_check_passed"]:
        return ZeroLabelFit(method, diag, "lack_of_support")
    try:
        oof, correction = domain_oof(source, target, target_groups=target_groups,
                                     seed=seed, exclude_race=exclude_race)
    except RuntimeError:
        return ZeroLabelFit(method, diag, "domain_fit_failed")
    domain = np.r_[np.zeros(len(source)), np.ones(len(target))]
    diag["domain_auroc"] = float(roc_auc_score(domain, oof))
    if diag["domain_auroc"] >= 1 - 1e-12:
        return ZeroLabelFit(method, diag, "domain_separation")
    weights, diagnostics = importance_weights(oof[:len(source)], correction[:len(source)])
    diag.update(diagnostics)
    pipe = make_pipeline(config, model, FEATURES)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipe.fit(source, y.astype(int), classifier__sample_weight=weights)
    except (ConvergenceWarning, np.linalg.LinAlgError):
        return ZeroLabelFit(method, diag, "outcome_fit_failed")
    return ZeroLabelFit(method, diag, pipeline=pipe, weights=weights)
