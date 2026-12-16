"""Synthetic checks, no access to IFLS or NHANES records."""
import unittest
from dataclasses import replace

from src.rq1 import fit, run_domain, PROTOCOL
from src.rq1_metrics import bootstrap_counts, evaluate, summarize, calibration_slope
from src.study_data import LABEL, FEATURES, split_domains

import numpy as np
import pandas as pd
import yaml
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss


def artificial(n=480):
    rng = np.random.default_rng(27)
    group = np.repeat(["White NH", "Black NH", "Hispanic", "Other"], n // 4)
    frame = pd.DataFrame(dict(age=rng.integers(18, 81, n), sex=rng.integers(1, 3, n), race_ethnicity=group,
                              bmi=rng.normal(25, 3, n), smoking_status=rng.choice(["never", "former"], n),
                              physical_activity=rng.integers(0, 2, n), heart_attack=rng.integers(0, 2, n),
                              stroke=rng.integers(0, 2, n), diabetes_label=rng.integers(0, 2, n)))
    frame.loc[::11, "bmi"] = np.nan
    frame.loc[::9, "smoking_status"] = pd.NA
    frame.index.name = "SEQN"
    other = frame.copy()
    other.index = pd.MultiIndex.from_arrays([np.arange(n) // 2, np.arange(n) % 2], names=["hhid14", "pid14"])
    return frame, other


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
        cls.domains = list(split_domains(*artificial(), cls.config))

    def test_reproducible_partitions(self):
        for a, b in zip(self.domains, split_domains(*artificial(), self.config), strict=True):
            self.assertEqual(list(a.manifest()), list(b.manifest()))

    def test_negative_controls(self):
        d = self.domains[0]
        for invalid in [replace(d, development=d.source), replace(d, target_train=d.target_test),
                        replace(d, source=pd.concat([d.source, d.target_test]),
                                development=pd.concat([d.development, d.target_test]))]:
            with self.assertRaises(ValueError):
                invalid.validate()
        d = self.domains[-1]
        changed = d.target_test.copy()
        ids = list(changed.index)
        ids[0] = (d.target_train.index[0][0], 99)
        changed.index = pd.MultiIndex.from_tuples(ids, names=changed.index.names)
        with self.assertRaisesRegex(ValueError, "Household"):
            replace(d, target_test=changed).validate()

    def test_missing_and_unseen_fit_only_on_training(self):
        d = self.domains[0]
        pipe = fit(self.config, "LR spline", d.development, FEATURES)
        prep = pipe["preprocessor"].named_transformers_
        self.assertAlmostEqual(prep["numeric"]["imputer"].statistics_[1], d.development.bmi.median())
        self.assertNotIn(d.name, prep["categorical"]["onehot"].categories_[1])
        p = pipe.predict_proba(d.target_test[FEATURES])
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        with self.assertRaises(ValueError):
            fit(self.config, "LR spline", d.source, [*FEATURES, LABEL])

    def test_smoke(self):
        result = run_domain(self.domains[0], self.config, 5, 3)
        self.assertEqual(len(result["metrics"]), 320)
        self.assertEqual(len(result["bootstrap"]), 160)
        table = result["bootstrap"].set_index(["model", "table", "method", "repetition"])
        for model in self.config["models"]:
            def values(table_name, method):
                return table.loc[(model, table_name, method, 1), "auroc"]
            self.assertAlmostEqual(values("reference_gap", "Target-trained minus M0"),
                                   values("external_validation", "Target-trained") - values("external_validation", "M0"))


class Metrics(unittest.TestCase):
    def test_ties_weights_and_clipping(self):
        y = [0, 1, 1, 0, 0, 1, 0, 1]
        p = [0, 0.2, 0.2, 0.9, 0.9, 1, 1, 0]
        w = np.array([1, 2, 0, 2, 2, 3, 1, 1])
        row = evaluate(y, p, [w])[0]
        self.assertTrue(np.isfinite(row).all())
        for i, fn in [(0, roc_auc_score), (4, brier_score_loss), (6, average_precision_score)]:
            self.assertAlmostEqual(row[i], fn(y, p, sample_weight=w))
        self.assertAlmostEqual(row[5], log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w))
        self.assertAlmostEqual(row[1], (w @ y) / (w @ p))
        for bad in [-0.1, 1.2, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                evaluate([0, 1], [bad, .5], [np.ones(2)])

    def test_known_calibration_and_offset(self):
        # Event fractions 0.2 and 0.8, with equal group sizes.
        y = [1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
        p = np.repeat([.2, .8], 5)
        row = evaluate(y, p, [np.ones(10)])[0]
        np.testing.assert_allclose(row[:4], [.8, 1., 0., 1.], atol=1e-9)
        from scipy.special import expit
        shifted = evaluate(y, expit(logit(p) + .6), [np.ones(10)])[0]
        np.testing.assert_allclose(shifted[2:4], [-.6, 1.], atol=1e-8)
        slope = evaluate(y, expit(logit(p) * 2), [np.ones(10)])[0][3]
        self.assertAlmostEqual(slope, .5)

    def test_edge_cases(self):
        w = np.ones((1, 4))
        self.assertTrue(np.isnan(evaluate([0]*4, [.5]*4, w)).all())
        for p in [[.5]*4, [.1, .2, .8, .9], [.1, .3, .3, .4]]:
            self.assertTrue(np.isnan(evaluate([0, 0, 1, 1], p, w)[0, 3]))
        self.assertTrue(np.isnan(calibration_slope(np.arange(4), np.array([0, 1, 0, 1]), w[0], 0, max_iter=0)))
        with self.assertRaises(ValueError):
            list(summarize(np.ones((4, 10)), .95))

    def test_clusters_and_independent_streams(self):
        units = pd.Index([0, 0, 1, 2, 2, 2])
        w = bootstrap_counts(units, 100, 42)
        np.testing.assert_equal(w, bootstrap_counts(units, 100, 42))
        self.assertFalse(np.array_equal(w, bootstrap_counts(units, 100, 1042)))
        np.testing.assert_equal(w[:, 0], w[:, 1])
        np.testing.assert_equal(w[:, 3], w[:, 5])
        self.assertTrue((w[:, [0, 2, 3]].sum(axis=1) == 3).all())
        with self.assertRaises(ValueError):
            bootstrap_counts(pd.Index([0, np.nan]), 2, 42)
