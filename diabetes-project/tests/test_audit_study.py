"""Negative controls using synthetic labels, never a survey test fold."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import pandas as pd
from src import d2
from src.model_updating import Scores


class LeakageControl(unittest.TestCase):
    def test_decision_ignores_unreleased_and_test_labels(self):
        rng = np.random.default_rng(288)
        def frame(n):
            x = pd.DataFrame(rng.normal(size=(n,8)),columns=d2.F)
            x[d2.Y] = rng.integers(0,2,n)
            x.index = pd.MultiIndex.from_arrays([np.arange(n)//2,np.arange(n)],names=["hhid14","pid14"])
            return x
        tr,te,src = frame(500),frame(80),frame(60)
        def scores(x):
            return Scores(rng.uniform(.1,.9,len(x)),rng.normal(size=(len(x),2)),("a","b"))
        train,test = scores(tr),scores(te)
        cfg = dict(seed=42,alpha=.025,zero_default="M0",closed_testing={"representative_seed":42})
        def trial(t,h):
            d = SimpleNamespace(name="synthetic",target_train=t,target_test=h,source=src)
            cache = train,test,{"M0":test.p,"Target-trained":1-test.p}
            with patch.object(d2,"fit") as fit:
                fit.return_value.predict_proba.return_value = np.column_stack([1-test.p,test.p])
                return d2.draw(d,"LR spline",cache,cfg,3,200)
        s,a,m,_ = trial(tr,te)
        changed = tr.copy()
        mask = np.ones(len(tr),bool)
        mask[d2.label_indices(len(tr),200,4,3)] = False
        changed.loc[mask,d2.Y] = 1-tr.loc[mask,d2.Y]
        t,b,r,_ = trial(changed,te.assign(**{d2.Y:1-te[d2.Y]}))
        pd.testing.assert_frame_equal(pd.DataFrame([s]),pd.DataFrame([t]))
        pd.testing.assert_frame_equal(pd.DataFrame([a]),pd.DataFrame([b]))
        self.assertNotEqual(m[0]["log_loss"],r[0]["log_loss"])
