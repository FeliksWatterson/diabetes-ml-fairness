import unittest
from copy import deepcopy
import pandas as pd
from src.d1_finalize import tune, canonical, check, ZERO, LOCK, verify


class D1Test(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            dict(target=t,model="LR",n_labels=25,repetition=0,alpha=a,
                 regret=r,log_loss=.4+r)
            for t,losses in [("A",[0,.1]),("B",[.2,.1])]
            for a,r in zip([.01,.05],losses)])

    def test_worst_domain_then_smaller(self):
        self.assertEqual(tune(self.frame,"alpha",[.01,.05])[0],.05)
        self.frame["regret"] = 0
        self.assertEqual(tune(self.frame,"alpha",[.01,.05])[0],.01)

    def test_missing_draw(self):
        with self.assertRaises(ValueError):
            tune(self.frame.iloc[1:],"alpha",[.01,.05])
        with self.assertRaises(ValueError):
            tune(pd.concat([self.frame,self.frame]),"alpha",[.01,.05])

    def test_zero_information_set(self):
        z = self.frame.assign(n_labels=0,method=["M0","U0-EM"]*2,regret=.1)
        more = pd.concat([z,z.assign(method="U0-pi-1.0",regret=0),
                          z.iloc[:1].assign(method="U0-IW",regret=0)])
        best,grid = tune(more,"method",ZERO)
        self.assertEqual(best,"M0")
        self.assertEqual(list(grid.method),ZERO[:2])

    def test_lock(self):
        c = {"alpha":.01,"rules":{"grouped":True}}
        pinned = canonical(c)
        c["pipeline_hash"] = pinned
        check(c,pinned)
        changed = deepcopy(c)
        changed["rules"]["grouped"] = False
        with self.assertRaises(ValueError):
            check(changed,pinned)
        changed.pop("pipeline_hash")
        changed["pipeline_hash"] = canonical(changed)
        with self.assertRaises(ValueError):
            check(changed,pinned)

    @unittest.skipUnless(LOCK.exists(),"release required")
    def test_release(self):
        c = verify()
        self.assertEqual(c["pipeline_hash"],
                         "d7fd5bb5ceeca9232a1a30afe3ae7d61b29b30e4bfce8947fcec70f55efa0861")
        self.assertEqual(c["zero_default"],c["zero_label"]["n0_default"])
        self.assertIn(c["alpha"],c["development"]["alpha"])
        self.assertNotIn("min_clusters",c["closed_testing"])
