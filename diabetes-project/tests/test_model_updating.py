"""Synthetic tests only, including independent reference calculations."""
import inspect
import unittest

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binom, chi2
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from src.model_updating import (Scores, Test as Step, fit_updates, closed_decision,
                                representatives, _separated, frozen_scores)
from src.update_evaluation import label_indices, sample_summary, hindsight


def sample(n=800, seed=71):
    rng = np.random.default_rng(seed)
    z = rng.normal(-1, 1, n)
    extra = rng.normal(size=(n, 3))
    return Scores(expit(z), extra, ("u", "v", "w")), rng.random(n)


class UpdatingTests(unittest.TestCase):
    def test_rank_nesting_and_reference_lrt(self):
        s, u = sample()
        y = (u < expit(.5 + .45 * s.z + .8 * s.extra[:, 0])).astype(int)
        x = np.column_stack([s.extra, s.extra[:, 0], s.z, np.ones(len(y))])
        path = fit_updates(Scores(s.p, x, tuple("abcdef")), y)
        self.assertEqual(path.design.dimension, 5)
        self.assertEqual([t.df for t in path.tests], [5, 4, 3])
        likelihoods = [c.ll for c in path.candidates.values()]
        self.assertTrue((np.diff(likelihoods) >= -1e-9).all())
        ref = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-11).fit(np.c_[s.z, s.extra], y)
        eta = ref.decision_function(np.c_[s.z, s.extra])
        ll = (y * eta - np.logaddexp(0, eta)).sum()
        self.assertAlmostEqual(ll, likelihoods[3], places=7)
        self.assertAlmostEqual(path.tests[0].p_value, chi2.sf(2*(ll - likelihoods[0]), 5))
        self.assertEqual(path.select(.05).selected, "M3")

    def test_known_intercept_slope_and_ranking(self):
        y = np.tile([1,0,0,0,0,1,1,1,1,0], 20)
        z = logit(np.tile(np.repeat([.2, .8], 5), 20))
        s = Scores(expit(z + .7), np.empty((len(y), 0)), ())
        path = fit_updates(s, y)
        np.testing.assert_allclose(path.candidates["M1"].beta, [-.7, 1], atol=1e-8)
        np.testing.assert_allclose(path.candidates["M2"].beta, [-.7, 1], atol=1e-8)
        np.testing.assert_array_equal(path.predict(s, "M0"), s.p)
        for m in ("M1", "M2"):
            self.assertEqual(roc_auc_score(y, s.p), roc_auc_score(y, path.predict(s, m)))
        reverse = fit_updates(s, 1-y)
        self.assertLess(reverse.candidates["M2"].beta[1], 0)
        self.assertAlmostEqual(roc_auc_score(y, reverse.predict(s, "M2")), 1-roc_auc_score(y, s.p))

    def test_exact_and_household_guard(self):
        s = Scores(np.full(25, .1), np.empty((25, 0)), ())
        y = np.r_[np.ones(7), np.zeros(18)]
        path = fit_updates(s, y)
        self.assertAlmostEqual(path.tests[0].p_value, 2 * binom.sf(6, 25, .1))
        clustered = fit_updates(s, y, groups=np.arange(25)//2)
        self.assertEqual(clustered.design.units, 13)
        self.assertEqual(clustered.tests[0].kind, "exact_count")
        with self.assertRaises(ValueError):
            fit_updates(s, y, groups=[None]*len(y))

    def test_household_inference_then_refit(self):
        s, u = sample()
        y, groups = (u < s.p).astype(int), np.arange(len(u))//2
        rows = representatives(groups)
        self.assertEqual(len(rows), 400)
        self.assertEqual(len(set(groups[rows])), 400)
        np.testing.assert_array_equal(rows, representatives(groups))
        result = fit_updates(s, y, groups=groups)
        subset = fit_updates(s.subset(rows), y[rows])
        self.assertEqual(result.tests, subset.tests)
        self.assertEqual(result.tests[0].kind, "lrt")
        # Changing labels of nonrepresentatives cannot affect the tests.
        changed = 1 - y
        changed[rows] = y[rows]
        refit = fit_updates(s, changed, groups=groups)
        self.assertEqual(result.tests, refit.tests)
        self.assertNotEqual(result.candidates["M1"].ll, refit.candidates["M1"].ll)
        self.assertAlmostEqual(result.predict(s, "M1").mean(), y.mean())
        self.assertEqual(fit_updates(s, y, groups=np.arange(len(y))).tests, fit_updates(s, y).tests)

    def test_invalid_labels_separation_and_convergence(self):
        s, u = sample()
        for n, expected in [(0,"no_labels"), (800,"single_class")]:
            path = fit_updates(s.subset(slice(n)), np.zeros(n))
            self.assertEqual(path.select(.05).reason, expected)
            self.assertEqual(path.resolve("M3"), ("M0", expected))
        with self.assertRaises(ValueError):
            fit_updates(s, np.full(len(u), np.nan))
        with self.assertRaises(ValueError):
            Scores(np.array([.5, 1.1]), np.empty((2,0)), ())
        separated = fit_updates(s, (s.z > 0).astype(int))
        self.assertIn("separation", separated.failure)
        self.assertEqual(separated.select(.05).selected, "M0")
        self.assertEqual(_separated(np.c_[np.ones(4), [1,2,2,3]], np.array([0,0,1,1])), "separation")
        fail = fit_updates(s, (u < s.p).astype(int), max_iter=0)
        self.assertEqual(fail.select(.05).reason, "full_nonconvergence")
        self.assertEqual(fail.resolve("M3"), ("M1", "nonconvergence"))
        with self.assertRaises(ValueError):
            fail.predict(s, "M3")

    def test_closed_gate_order(self):
        for rejected in range(4):
            tests = [Step(f"M{i}", "M3", "lrt", 0, 5-i, .05 if i == rejected else .01) for i in range(3)]
            result = closed_decision(3, tests, .05)
            self.assertEqual(result.selected, f"M{rejected}")
            self.assertEqual(len(result.tests), min(rejected + 1, 3))
        with self.assertRaises(ValueError):
            closed_decision(3, [Step("M0", "M1", "lrt", 1, 1, .8)], .05)
        self.assertEqual(closed_decision(1, [Step("M0", "M1", "lrt", 1, 1, np.nan)], .05).reason, "invalid_test")

    def test_reuse_and_no_oracle(self):
        s, u = sample()
        path = fit_updates(s, (u < s.p).astype(int))
        self.assertEqual(list(inspect.signature(path.select).parameters), ["alpha"])
        before = path.select(.05)
        for loss in ({"M0":.1,"M1":.2,"M2":.3,"M3":.4}, {"M0":.4,"M1":.3,"M2":.2,"M3":.1}):
            self.assertGreaterEqual(hindsight(loss, before.selected)["regret"], 0.)
            self.assertEqual(path.select(.05), before)
        with self.assertRaises(ValueError):
            hindsight({"M0": .3, "Target-trained":.1}, "M0")
        levels = [path.select(a).selected for a in [.01,.025,.05,.1,.2]]
        self.assertEqual(levels, sorted(levels))

    def test_label_budget(self):
        small = label_indices(1000, 25, 4, 7)
        large = label_indices(1000, 800, 4, 7)
        np.testing.assert_array_equal(small, large[:25])
        self.assertEqual(len(set(large)), 800)
        self.assertFalse(np.array_equal(small, label_indices(1000, 25, 4, 8)))
        self.assertEqual(sample_summary(small, np.zeros(25), small//2)["n_negative"], 25)
        self.assertEqual(len(label_indices(1000, 0, 4, 7)), 0)
        with self.assertRaises(ValueError):
            label_indices(20, 25, 4, 7)
        with self.assertRaises(ValueError):
            sample_summary(small, np.zeros(26))
