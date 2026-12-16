"""Synthetic RQ2-E01 checks. No study records or target test outcomes."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning

from src.shift_diagnosis import diagnose, domain_folds, domain_oof, InsufficientGroups


def population(n=60):
    rng = np.random.default_rng(427)
    return pd.DataFrame({
        "age": np.arange(n) % 50 + 20,
        "sex": rng.integers(1, 3, n),
        "race_ethnicity": ["A", "B"] * (n // 2),
        "bmi": rng.normal(24, 2, n),
        "smoking_status": rng.choice(["never", "former", "current"], n),
        "physical_activity": rng.integers(0, 2, n),
        "heart_attack": rng.integers(0, 2, n),
        "stroke": rng.integers(0, 2, n),
    })


def item(table, variable, metric, level=""):
    found = table.loc[(table.variable == variable) & (table.metric == metric) & (table.level == level)]
    if len(found) != 1:
        raise AssertionError((variable, metric, level, len(found)))
    return found.iloc[0]


class ShiftDiagnostics(unittest.TestCase):
    def setUp(self):
        self.source = population()
        self.target = self.source.copy()
        self.prob = np.linspace(0., 1., len(self.source))

    def measured(self, **kwargs):
        return diagnose(self.source, self.target, self.prob, self.prob, **kwargs)

    def test_identical_distributions_clipped_logits_and_no_leaked_prevalence(self):
        result = self.measured()
        for variable in ["age", "bmi", "probability", "logit"]:
            for metric in ["smd", "ks", "wasserstein", "js"]:
                self.assertAlmostEqual(item(result, variable, metric).value, 0.)
        self.assertAlmostEqual(item(result, "domain", "domain_auc").value, .5)
        self.assertAlmostEqual(item(result, "logit", "sd_source").value,
                               logit(np.clip(self.prob, 1e-6, 1 - 1e-6)).std(ddof=1))
        self.assertFalse(result.metric.str.startswith("prevalence").any())
        self.assertEqual(item(result, "outcome", "n_labeled").value, 0)

    def test_known_differences_union_categories_and_explicit_label_budget(self):
        self.target["age"] += 5
        self.target["race_ethnicity"] = ["A", "C", None] * 20
        self.target.loc[:11, "bmi"] = np.nan
        result = self.measured(source_y=np.tile([1, 0], 30), labeled_y=[0, 0, 0, 1])
        self.assertAlmostEqual(item(result, "bmi", "missing_delta").value, .2)
        self.assertAlmostEqual(item(result, "age", "wasserstein").value, 5.)
        self.assertAlmostEqual(item(result, "age", "smd").value, 5 / self.source.age.std())
        self.assertAlmostEqual(item(result, "age", "ks").value, 10 / 60)
        self.assertAlmostEqual(item(result, "race_ethnicity", "smd", "C").value, np.sqrt(2))
        self.assertAlmostEqual(item(result, "race_ethnicity", "unseen_target_fraction").value, .5)
        expected = jensenshannon(np.array([0, 30, 30, 0]) + 1e-6, np.array([20, 20, 0, 20]) + 1e-6, base=2)**2
        self.assertAlmostEqual(item(result, "race_ethnicity", "js").value, expected)
        self.assertAlmostEqual(item(result, "outcome", "prevalence_delta").value, -.25)
        self.assertEqual(item(result, "outcome", "n_labeled").value, 4)

    def test_sparse_and_constant_distributions_have_explicit_status(self):
        self.source["age"] = 30
        self.target["age"] = 20
        self.source["bmi"] = np.nan
        self.target["bmi"] = np.nan
        self.source["heart_attack"] = pd.NA
        self.target["heart_attack"] = pd.NA
        result = self.measured(labeled_y=[])
        self.assertEqual(item(result, "age", "smd").status, "zero_variance")
        self.assertGreater(item(result, "age", "js").value, .99)
        self.assertEqual(item(result, "bmi", "ks").status, "no_observed_values")
        self.assertFalse(result.metric.eq("prevalence_target").any())
        self.assertGreater(item(result, "domain", "domain_auc").value, .99)

    def test_reject_outcome_columns_bad_predictions_and_budget_errors(self):
        with self.assertRaises(ValueError):
            domain_oof(self.source, self.target.assign(diabetes_label=1))
        for bad in [np.nan, -0.1, np.inf, 1.2]:
            with self.assertRaises(ValueError):
                diagnose(self.source, self.target, self.prob, np.full(60, bad))
        for labels in [[1] * 61, [1, -1], [1, np.nan], [1, .4]]:
            with self.assertRaises(ValueError):
                self.measured(labeled_y=labels)

    def test_domain_group_integrity_and_fold_local_ratios(self):
        ns, nt = 60, 34
        target = self.target.iloc[:nt].copy()
        households = np.arange(nt) // 2
        target.index = pd.MultiIndex.from_arrays([households, np.arange(nt) % 2], names=["hhid14", "pid14"])
        p, ratios = domain_oof(self.source, target)
        repeat, _ = domain_oof(self.source, target[target.columns[::-1]], target_groups=households)
        np.testing.assert_allclose(p, repeat, atol=1e-12)
        held = []
        for train, test in domain_folds(ns, nt, households):
            self.assertFalse(set(train) & set(test))
            ft, vt = train[train >= ns] - ns, test[test >= ns] - ns
            self.assertFalse(set(households[ft]) & set(households[vt]))
            np.testing.assert_allclose(ratios[test], (train < ns).sum() / len(ft))
            held.extend(test)
        np.testing.assert_equal(np.sort(held), np.arange(ns + nt))
        self.assertTrue(((p > 0) & (p < 1)).all())
        with self.assertRaises(ValueError):
            domain_oof(self.source, target, target_groups=np.arange(nt))
        with self.assertRaises(ValueError):
            domain_oof(self.source, self.target, target_groups=pd.Series(np.arange(60))[::-1])
        with self.assertRaises(InsufficientGroups):
            domain_oof(self.source, self.target, target_groups=np.ones(60))
        tiny = self.measured(target_groups=np.ones(60))
        self.assertEqual(item(tiny, "domain", "domain_auc").status, "insufficient_groups")

    def test_excluding_race_removes_perfect_domain_signal(self):
        self.target["race_ethnicity"] = "novel"
        p, _ = domain_oof(self.source, self.target)
        self.assertGreater(p[60:].min(), p[:60].max())
        without, _ = domain_oof(self.source, self.target, exclude_race=True)
        np.testing.assert_allclose(without, .5, atol=1e-8)

    def test_failed_domain_fit_is_explicit(self):
        with patch("src.shift_diagnosis.LogisticRegression.fit", side_effect=ConvergenceWarning()):
            result = self.measured()
            self.assertEqual(item(result, "domain", "domain_auc").status, "domain_fit_failed")
            self.assertTrue(np.isnan(item(result, "domain", "domain_auc").value))


if __name__ == "__main__":
    unittest.main()
