"""RQ4 unit and integration checks on synthetic covariates only."""
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
import yaml

from src.rq1 import PROTOCOL
from src.study_data import FEATURES
from src.zero_label import (EPS, PREVALENCE_FACTORS, fit_em, fit_iw, fit_pi,
                            importance_weights, source_calibration)


class PriorUpdateTests(unittest.TestCase):
    def test_all_relative_factors_and_provenance(self):
        train = np.array([0., .02, .05, .2, .4, .6])
        test = np.array([.7, .9, .98, .99])
        for factor in PREVALENCE_FACTORS:
            fitted = fit_pi(train, .15, provenance="oracle_train", factor=factor)
            self.assertEqual(fitted.status, "ok")
            self.assertEqual(fitted.diagnostics["provenance"], "oracle_train")
            self.assertAlmostEqual(fitted.predict(train).mean(), factor * .15)
            self.assertGreater(fitted.predict(test).mean(), factor * .15)
            np.testing.assert_allclose(logit(fitted.predict(test)) - logit(test), fitted.offset)
        clipped = fit_pi(np.r_[train, 1.], .9, provenance="external", factor=1.2)
        self.assertTrue(clipped.diagnostics["clipped"])
        self.assertAlmostEqual(clipped.predict(np.r_[train, 1.]).mean(), 1 - EPS)
        for source in ("target_test", "unknown", None):
            with self.assertRaises(ValueError):
                fit_pi(train, .1, provenance=source)

    def test_source_calibration_and_recovery_of_known_prior(self):
        # Pr(high|positive)=.8, Pr(high|negative)=.2. With source prior .5,
        # M0 posteriors are .8 and .2. At target prior .25, Pr(high)=.35.
        y = [1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
        p = np.repeat([.2, .8], 5)
        diag = source_calibration(y, p)
        self.assertAlmostEqual(diag["calibration_intercept"], 0.)
        self.assertAlmostEqual(diag["calibration_slope"], 1.)
        self.assertIsNone(source_calibration([1, 1], [.3, .4])["calibration_slope"])
        train = np.repeat([.2, .8], [13, 7])
        result = fit_em(train, .5)
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.diagnostics["converged"])
        self.assertAlmostEqual(result.diagnostics["estimated_prevalence"], .25, places=6)
        self.assertLessEqual(result.diagnostics["last_change"], 1e-8)
        self.assertAlmostEqual(result.offset, logit(.25), places=6)
        self.assertAlmostEqual(roc_auc_score(y, p), roc_auc_score(y, result.predict(p)))
        self.assertAlmostEqual(fit_em(p, .5).offset, 0.)

    def test_em_unavailable_is_explicit(self):
        for result, reason in [
            (fit_em([.2, .3], 0.), "single_class_source"),
            (fit_em([.5, .5], .5), "constant_scores"),
            (fit_em([.6, .8], .5), "boundary_solution"),
            (fit_em([.02, .08], .5), "boundary_solution"),
            (fit_em([.2, .8, .2], .5, max_iter=1), "iteration_limit"),
        ]:
            self.assertEqual(result.status, "unavailable")
            self.assertEqual(result.reason, reason)
            self.assertFalse(result.diagnostics["converged"])
            with self.assertRaises(RuntimeError):
                result.predict([.5])
        for bad in ([], [np.nan], [.9, 1.1], [[.5]], [-.1]):
            with self.assertRaises(ValueError):
                fit_em(bad, .5)
            with self.assertRaises(ValueError):
                fit_pi(bad, .5, provenance="external")


class ImportanceWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
        rng = np.random.default_rng(555)
        n = 520
        x = pd.DataFrame(dict(age=rng.integers(18, 81, n), sex=rng.integers(1, 3, n),
                              race_ethnicity=rng.choice(["A", "B"], n), bmi=rng.normal(26, 3, n),
                              smoking_status=rng.choice(["current", "former", "never"], n),
                              physical_activity=rng.integers(0, 2, n), heart_attack=rng.integers(0, 2, n),
                              stroke=rng.integers(0, 2, n)))
        y = rng.binomial(1, expit(-1 + (x.age - 45) / 22))
        x.loc[::11, "bmi"] = np.nan
        x.loc[::7, "smoking_status"] = pd.NA
        cls.source, cls.y = x.iloc[:300].copy(), pd.Series(y[:300])
        cls.target, cls.test = x.iloc[300:480].copy(), x.iloc[480:].copy()
        cls.target["age"] = cls.target.age.clip(lower=40)
        cls.target.index = pd.MultiIndex.from_arrays([np.arange(180) // 2, np.arange(180) % 2],
                                                      names=["hhid14", "pid14"])

    def fit(self, *, target=None, source=None, y=None, model="LR spline", **kw):
        return fit_iw(self.source if source is None else source, self.y if y is None else y,
                      self.target if target is None else target, self.config, model, **kw)

    def test_sampling_correction_clipping_normalization_ess(self):
        ratios = np.array([2., 3., 4.])
        w, diag = importance_weights(1 / (1 + ratios), ratios)
        np.testing.assert_allclose(w, np.ones(3))
        self.assertAlmostEqual(diag["ess"], 3.)
        p = np.array([0, .5, 1])
        w, diag = importance_weights(p, ratios)
        clipped = np.array([.05, 3., 20.])
        np.testing.assert_allclose(w, clipped / clipped.mean())
        self.assertAlmostEqual(diag["clipped_fraction"], 2 / 3)
        self.assertAlmostEqual(diag["ess"], 9 / np.sum(w**2))
        with self.assertRaises(ValueError):
            importance_weights(p, [1., 0., 1.])

    def test_both_family_fits_and_grouped_repeatability(self):
        first = self.fit()
        self.assertEqual(first.status, "ok")
        for model in self.config["models"]:
            fit = self.fit(model=model, target_groups=self.target.index.get_level_values("hhid14"))
            self.assertEqual(fit.status, "ok")
            np.testing.assert_array_equal(fit.weights, first.weights)
            self.assertEqual(fit.pipeline.feature_names_in_.tolist(), FEATURES)
            self.assertAlmostEqual(fit.weights.mean(), 1.)
            self.assertTrue(0 < fit.diagnostics["ess_fraction"] <= 1)
            self.assertTrue(0 <= fit.diagnostics["domain_auroc"] <= 1)
            pred = fit.predict(self.test)
            self.assertTrue(((pred >= 0) & (pred <= 1)).all())

    def test_support_and_reduced_variant(self):
        target = self.target.assign(race_ethnicity="unseen")
        fit = self.fit(target=target)
        self.assertEqual(fit.reason, "lack_of_support")
        self.assertIn("race_ethnicity", fit.diagnostics["unsupported_features"])
        reduced = self.fit(target=target, exclude_race=True)
        self.assertEqual(reduced.status, "ok")
        self.assertEqual(reduced.method, "U0-IW-no-race")
        self.assertEqual(reduced.pipeline.feature_names_in_.tolist(), FEATURES)
        unsupported = target.assign(smoking_status="new")
        self.assertEqual(self.fit(target=unsupported, exclude_race=True).reason, "lack_of_support")
        self.assertEqual(self.fit(target=target.assign(age=95), exclude_race=True).reason, "lack_of_support")
        self.assertEqual(self.fit(source=self.source.assign(bmi=np.nan)).reason, "lack_of_support")
        self.assertEqual(self.fit(target=self.target.iloc[:6]).reason, "insufficient_units")
        self.assertEqual(self.fit(y=np.ones(len(self.source))).reason, "single_class_source")

    def test_guard_against_label_leakage_and_failed_domain_fitting(self):
        with self.assertRaises(ValueError):
            self.fit(target=self.target.assign(diabetes_label=0))
        with self.assertRaises(ValueError):
            self.fit(y=self.y.iloc[::-1])
        with self.assertRaises(ValueError):
            self.fit(target_groups=np.arange(len(self.target)))
        with patch("src.zero_label.domain_oof", side_effect=RuntimeError("no convergence")):
            self.assertEqual(self.fit().reason, "domain_fit_failed")
        probs = np.r_[np.zeros(len(self.source)), np.ones(len(self.target))]
        with patch("src.zero_label.domain_oof", return_value=(probs, np.ones_like(probs))):
            self.assertEqual(self.fit().reason, "domain_separation")
