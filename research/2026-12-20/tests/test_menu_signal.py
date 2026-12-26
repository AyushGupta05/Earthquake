import unittest
import numpy as np

from experiments.menu_signal import match,issue,components
from experiments.signal_audit import score


class Signal(unittest.TestCase):
    def test_equal_values_weighted(self):
        x = np.array([4.,3.,3.,1.,5.])
        w = np.array([1.,2.,3.,1.,0.])
        f = match(x,w,3.5)
        np.testing.assert_array_equal(f.apply(x),[1.,.5,.5,0.,1.])
        self.assertEqual((match(x,w,7.).apply(x)*w).sum(),7.)
        np.testing.assert_array_equal(match(x,w,0.).apply(x),0.)
        with self.assertRaises(ValueError):
            match(x,w,7.1)

    def test_decision_and_audit(self):
        n = 6
        b = np.array([3.94,4.01,4.96,5.5,2.,4.])
        q = np.array([6.,4.4,7.,8.,2.5,3.8])
        acts = np.c_[b,q]
        data = components(b,q,b,acts,[[5.,1.],[5.,18.]],5.)
        count = np.array([[2,2],[1,1],[3,2],[2,2],[2,1],[1,1]])
        z,log = issue(data,np.ones(n),count,data,count,5.)
        new = z["P88"]
        self.assertEqual((new>b).sum(),2)
        self.assertLess(new[0],3.95)
        self.assertEqual(new[3],b[3])
        for key in ("constant","magnitude","gap","motion","span"):
            self.assertAlmostEqual(log[key+"_test_budget"],log["target"])
        y = np.array([5.,5.,5.,5.,3.,4.2])
        def repeat(v):
            return np.repeat(v[:,None],3,axis=1)
        context = dict(y=y,high=y>=5.,ev=np.arange(n),seq=np.arange(n))
        controls = dict.fromkeys(("mix","pool","eqdgr"),repeat(b))
        rows = list(score(context,5.,controls,repeat(b),repeat(count[:,1]!=1),
                          {"P88":repeat(new)}))
        self.assertEqual(len(rows),12)
        self.assertTrue(all(row["point_pass"] and row["vs82_harmed"]==0 and
                            row["vs82_changed"]==2 for row in rows))
        self.assertAlmostEqual(rows[0]["vs82_high_per_unit"],1.)
        self.assertAlmostEqual(rows[0]["vs82_per_unit"],1.)
        base,_ = issue(data,np.ones(n),np.ones_like(count),data,count,5.)
        np.testing.assert_array_equal(base["P88"],new)
        for key in ("constant","magnitude","gap","motion","span"):
            np.testing.assert_array_equal(base[key],b)
        with self.assertRaises(ArithmeticError):
            issue(data,np.ones(n),count,data,count[:,::-1],5.)
