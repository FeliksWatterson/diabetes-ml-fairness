"""RQ2-E02/03. Frozen source features, nested unpenalized fits, closed tests.

The selection API receives no validation outcome, losses or oracle decisions.
Only the restricted model changes between tests. The alternative is fixed.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import brentq, linprog
from scipy.special import expit, logit
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .study_data import FEATURES

LEVELS = ("M0", "M1", "M2", "M3")
RANK_TOL = 1e-9
MAX_COND = 1e10


@dataclass(frozen=True)
class Scores:
    """Cache M0 and correction columns before drawing labels. No outcome column."""
    p: np.ndarray
    extra: np.ndarray
    names: tuple

    def __post_init__(self):
        p, x = np.asarray(self.p, float), np.asarray(self.extra, float)
        if p.ndim != 1 or x.shape != (len(p), len(self.names)) or not np.isfinite(x).all():
            raise ValueError("Invalid source basis")
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid source probability")
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "extra", x)

    @cached_property
    def z(self):
        return logit(np.clip(self.p, 1e-12, 1 - 1e-12))

    def subset(self, indices):
        return Scores(self.p[indices], self.extra[indices], self.names)


def frozen_scores(pipeline, X):
    """Apply an already fitted eight-predictor source pipeline without refitting."""
    if list(X.columns) != FEATURES or list(pipeline.feature_names_in_) != FEATURES:
        raise ValueError("Expected eight predictors in protocol order and no labels")
    prep, clf = pipeline["preprocessor"], pipeline["classifier"]
    matrix = prep.transform(X)
    if not np.array_equal(clf.classes_, [0, 1]):
        raise ValueError("Expected classes 0/1")
    p = clf.predict_proba(matrix)[:, 1].astype(float)
    if isinstance(clf, LogisticRegression):
        names = tuple(prep.get_feature_names_out())
        return Scores(p, matrix, names)
    if isinstance(clf, XGBClassifier):
        sex_levels = prep.named_transformers_["categorical"]["onehot"].categories_[0]
        binary = np.flatnonzero(sex_levels == 2)
        sex2 = matrix[:, 2 + binary[0]] if binary.size else np.zeros(len(p))
        return Scores(p, np.column_stack((matrix[:, :2], sex2)), ("age", "bmi", "sex_2"))
    raise ValueError("Unsupported model family")


@dataclass(frozen=True)
class Design:
    names: tuple
    mean: np.ndarray
    scale: np.ndarray
    keep: np.ndarray
    full: int
    units: int
    reason: str

    def matrix(self, scores):
        if scores.names != self.names:
            raise ValueError("Different correction basis")
        selected = (scores.extra[:, self.keep] - self.mean[self.keep]) / self.scale[self.keep]
        return np.column_stack((np.ones(len(scores.p)), scores.z, selected))

    @property
    def dimension(self):
        return 2 + len(self.keep)

    @property
    def kept_names(self):
        return [self.names[i] for i in self.keep]


def design_for(scores, units):
    """Design-only truncation. QR eliminates aliases but never removes 1 or z."""
    n, m = scores.extra.shape
    mean = scores.extra.mean(axis=0) if n else np.zeros(m)
    scale = scores.extra.std(axis=0) if n else np.ones(m)
    scale[scale < RANK_TOL] = 1
    keep = np.array([], dtype=int)
    if n == 0:
        full, reason = 0, "no_labels"
    elif units < 50:
        full, reason = 1, "fewer_than_50_units"
    else:
        base = np.column_stack((np.ones(n), scores.z))
        if np.linalg.cond(base) > 1 / RANK_TOL:
            full, reason = 1, "nonidentifiable_slope"
        else:
            q = np.linalg.qr(base, mode="reduced")[0]
            scaled = (scores.extra - mean) / scale
            residual = scaled - q @ (q.T @ scaled)
            _, r, piv = qr(residual, mode="economic", pivoting=True)
            keep = piv[:np.count_nonzero(np.abs(np.diag(r)) > RANK_TOL * np.sqrt(n))]
            if not len(keep):
                full, reason = 2, "no_independent_corrections"
            elif units < max(200, 25 * (2 + len(keep))):
                full, reason = 2, "insufficient_units_for_revision"
            else:
                full, reason = 3, ""
    return Design(scores.names, mean, scale, keep, full, units, reason)


def _loglik(y, eta):
    return float(-np.logaddexp(0, (1 - 2 * y) * eta).sum())


def _separated(X, y):
    """A separating direction has all signed margins >= 0 and at least one > 0."""
    signed = (2 * y[:, None] - 1) * X
    res = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(y)),
                  bounds=(-1, 1), method="highs")
    if not res.success:
        return "separation_check_failed"
    return "separation" if -res.fun > 1e-7 else ""


def _mle(X, y, max_iter):
    """Damped Newton. A strictly positive vector in the signed left nullspace
    certifies overlap. Use the LP for borderline or failed fits only.
    """
    beta = np.zeros(X.shape[1])
    beta[0] = logit(y.mean())
    if np.linalg.cond(X) > MAX_COND:
        return None, "rank_or_condition"
    reason = "nonconvergence"
    for _ in range(max_iter):
        eta = X @ beta
        p = expit(eta)
        score = X.T @ (y - p)
        info = X.T @ ((p * (1 - p))[:, None] * X)
        if np.linalg.cond(info) > MAX_COND:
            reason = "ill_conditioned_information"
            break
        if np.max(np.abs(score)) < 1e-8:
            margin = (2 * y - 1) * (y - p - X @ np.linalg.lstsq(X, y - p, rcond=None)[0])
            if margin.min() < 1e-8:
                reason = _separated(X, y)
                if reason:
                    return None, reason
            return beta, ""
        step = np.linalg.solve(info, score)
        old = _loglik(y, eta)
        for _ in range(32):
            trial = beta + step
            if _loglik(y, X @ trial) >= old - 1e-11:
                beta = trial
                break
            step /= 2
        else:
            break
    return None, _separated(X, y) or reason


@dataclass(frozen=True)
class Candidate:
    level: int
    beta: np.ndarray | None
    ll: float
    reason: str

    @property
    def available(self):
        return self.beta is not None

    @property
    def df(self):
        if not self.available:
            return None
        return self.level if self.level < 3 else len(self.beta)

    def eta(self, matrix):
        if not self.available:
            raise ValueError(self.reason)
        return matrix[:, :len(self.beta)] @ self.beta


@dataclass(frozen=True)
class Test:
    null: str
    alternative: str
    kind: str
    statistic: float
    df: int
    p_value: float
    reason: str = ""


@dataclass(frozen=True)
class Decision:
    selected: str
    reason: str
    tests: tuple


def closed_decision(full, tests, alpha):
    """Gatekeeping for the nested family of restrictions. Never skip a null."""
    if not 0 < alpha < 1 or full not in range(4):
        raise ValueError("Invalid alpha or full model")
    used = []
    for level in range(full):
        t = tests[level]
        if t.null != LEVELS[level] or t.alternative != LEVELS[full]:
            raise ValueError("Tests must use ordered nulls against a common full model")
        used.append(t)
        if t.reason or not 0 <= t.p_value <= 1:
            return Decision("M0", t.reason or "invalid_test", tuple(used))
        if t.p_value >= alpha:
            return Decision(t.null, "", tuple(used))
    return Decision(LEVELS[full], "", tuple(used))


def _exact_intercept(p, observed):
    # Poisson-binomial count distribution (independent, nonidentical Bernoulli).
    mass = np.array([1.])
    for prob in p:
        mass = np.convolve(mass, [1 - prob, prob])
    return float(min(1., 2 * min(mass[:observed + 1].sum(), mass[observed:].sum())))


def _cluster_score(X, y, eta, nuisance, codes):
    """Working-independence score with nuisance adjustment and household meat."""
    p = expit(eta)
    A, B = X[:, :nuisance], X[:, nuisance:]
    if nuisance:
        AtW = A.T * (p * (1 - p))
        if np.linalg.cond(AtW @ A) > MAX_COND:
            raise np.linalg.LinAlgError("singular_nuisance")
        B = B - A @ np.linalg.solve(AtW @ A, AtW @ B)
    by_group = np.zeros((codes.max() + 1, B.shape[1]))
    np.add.at(by_group, codes, B * (y - p)[:, None])
    total, meat = by_group.sum(axis=0), by_group.T @ by_group
    if np.linalg.cond(meat) > MAX_COND:
        raise np.linalg.LinAlgError("singular_cluster_covariance")
    return float(total @ np.linalg.solve(meat, total))


@dataclass
class UpdatePath:
    design: Design
    candidates: dict
    tests: tuple
    failure: str

    def select(self, alpha):
        if not 0 < alpha < 1:
            raise ValueError("Invalid alpha")
        if self.failure:
            return Decision("M0", self.failure, ())
        return closed_decision(self.design.full, self.tests, alpha)

    def resolve(self, requested):
        """For fixed strategies only. Adaptive selection handles test failures separately."""
        level = LEVELS.index(requested)
        while not self.candidates[LEVELS[level]].available:
            level -= 1
        return LEVELS[level], self.candidates[requested].reason

    def predict(self, scores, method):
        if method == "M0":
            return scores.p.copy()
        return expit(self.candidates[method].eta(self.design.matrix(scores)))


def fit_updates(scores, y, *, groups=None, max_iter=80):
    """Fit once per label subset. Supply groups for household data, even singleton households."""
    y = np.asarray(y, dtype=float)
    if y.shape != scores.p.shape or not np.isin(y, [0., 1.]).all():
        raise ValueError("Expected one binary label per released observation")
    codes = None
    units = len(y)
    if groups is not None:
        if len(groups) != len(y):
            raise ValueError("Group length mismatch")
        codes, unique = pd.factorize(np.asarray(groups))
        if (codes < 0).any():
            raise ValueError("Missing group")
        units = len(unique)
    design = design_for(scores, units)
    X = design.matrix(scores)
    candidates = {"M0": Candidate(0, np.array([0., 1.]), _loglik(y, scores.z), "")}
    failure = "no_labels" if not len(y) else "single_class" if np.unique(y).size < 2 else ""
    for level in (1, 2, 3):
        reason = failure or (design.reason if level > design.full else "")
        beta = None
        if not reason:
            if level == 1:
                a = brentq(lambda value: expit(scores.z + value).sum() - y.sum(), -80, 80)
                beta = np.array([a, 1.])
            else:
                try:
                    beta, reason = _mle(X[:, :2] if level == 2 else X, y, max_iter)
                except np.linalg.LinAlgError:
                    reason = "singular_information"
        ll = _loglik(y, X[:, :len(beta)] @ beta) if beta is not None else np.nan
        candidates[LEVELS[level]] = Candidate(level, beta, ll, reason)
    full = candidates[LEVELS[design.full]]
    if not failure and not full.available:
        failure = "full_" + full.reason
    if not failure and groups is not None and units < 50:
        failure = "too_few_households"
    tests = []
    if not failure:
        for level in range(design.full):
            null = candidates[LEVELS[level]]
            kind = "cluster_score" if codes is not None else ("exact_count" if design.full == 1 else "lrt")
            df = full.df - level
            reason, stat, pval = null.reason, np.nan, np.nan
            if not reason:
                try:
                    if kind == "cluster_score":
                        stat = _cluster_score(X[:, :full.df], y, null.eta(X), level, codes)
                        pval = chi2.sf(stat, df)
                    elif kind == "exact_count":
                        stat = int(y.sum())
                        pval = _exact_intercept(expit(scores.z), stat)
                    else:
                        stat = 2 * (full.ll - null.ll)
                        if stat < -1e-7:
                            reason = "likelihood_order"
                        else:
                            stat = max(0., stat)
                            pval = chi2.sf(stat, df)
                except np.linalg.LinAlgError as exc:
                    reason = str(exc)
            tests.append(Test(LEVELS[level], LEVELS[design.full], kind, stat, df, float(pval), reason))
    return UpdatePath(design, candidates, tuple(tests), failure)
