import unittest
import numpy as np
import pandas as pd
from src.rq34 import R3,R4,first,example,wilson,classify,MANIFEST
from src.rq34_report import verify


class Phase5(unittest.TestCase):
    def test_nstar(self):
        rates = [.8,.4,.1,.1,.1,.8,.9]
        self.assertEqual(first(rates),0)
        self.assertEqual(first(rates,True),400)
        self.assertIsNone(first([.79]*7))
        np.testing.assert_allclose(wilson(.56),[.46228,.65328],atol=1e-5)

    def test_failure_and_edges(self):
        t = pd.DataFrame(dict(target="A",model="M",n_labels=25,repetition=[0,1,2,3],
                              status=["ok","ok","fallback","ok"],o_e=[.9,1.1,1,1],
                              calibration_slope=[1.2,.8,1,np.nan],auroc=.72))
        out = classify(pd.concat([t.assign(method="Adaptive"),t.assign(method="M0",auroc=.7)]))
        self.assertEqual(out.joint.tolist(),[True,True,False,False])
        self.assertFalse(out.discrimination.iloc[2])

    def test_riley(self):
        sizes = example()["quadrature"]
        self.assertEqual(sizes["oe_package"],905)
        self.assertEqual(sizes["auroc"],4252)
        self.assertLess(abs(sizes["slope"]/4544-1),.005)

    @unittest.skipUnless(MANIFEST.exists(),"requires Phase 5")
    def test_integrity(self):
        verify()
        t = pd.read_csv(R3/"success.csv")
        self.assertEqual(len(t),140)
        self.assertTrue(t.total.eq(100).all())
        b = pd.read_csv(R3/"stability.csv")
        np.testing.assert_allclose(b.groupby(["target","model","criterion","sustained"]).probability.sum(),1)
        z = pd.read_csv(R4/"sensitivity.csv")
        self.assertEqual(len(z),50)
        self.assertTrue(z.provenance.eq("oracle_train").all())
        np.testing.assert_allclose(z.groupby(["target","model"]).auroc.std(),0,atol=1e-10)
        h = pd.read_csv(R3/"household_bounds.csv")
        self.assertTrue((h.by_n_lower<=h.by_n_upper).all())
        self.assertTrue(h.groupby("model").by_n_upper.apply(lambda x:x.is_monotonic_increasing).all())
