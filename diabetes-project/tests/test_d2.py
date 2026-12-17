import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src import d2
from src.d2_report import RELEASE,verify_report,validate
from src.rq1_metrics import evaluate


class D2Tests(unittest.TestCase):
    def test_changed_lock_blocks_before_data(self):
        with patch.object(d2,"verify",return_value={"pipeline_hash":"different"}):
            with self.assertRaises(ValueError):
                d2.guard()

    def test_household_paired_loss(self):
        y = np.array([0,1,0,1,1,0])
        p = np.array([0,.9,.2,1,.6,.4])
        w = d2.bootstrap_counts(pd.Index(["a","a","b","c","d","d"]),100,42).astype(float)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w[:,4],w[:,5])
        expected = evaluate(y,p,w)[:,[5,4]]
        ok = np.isfinite(expected).all(axis=1)
        actual = (w/w.sum(axis=1,keepdims=True)) @ d2.losses(y,p).T
        np.testing.assert_allclose(actual[ok],expected[ok])

    @unittest.skipUnless(RELEASE.exists(),"requires archived D2")
    def test_campaign(self):
        self.assertEqual(verify_report()["pipeline_hash"],d2.PIN)
        c,_ = d2.guard()
        validate(c,*[pd.read_parquet(d2.D/(k+".parquet")) for k in ["samples","decisions","metrics"]])
        t = pd.read_csv(d2.D/"paired_ci.csv")
        self.assertTrue(t.boot_valid.eq(1000).all())
        same = t[(t.n_labels==0)&(t.method=="M0")&(t.comparison=="Adaptive_minus_method")]
        self.assertEqual(len(same),4)
        self.assertTrue(same[["estimate","ci_low","ci_high"]].eq(0).all().all())
