import json
import unittest

import numpy as np

from experiments.deadline import Rule,assess,fit


class Operators(unittest.TestCase):
    def test_three_steps(self):
        rng = np.random.default_rng(589)
        n = 74
        u,v,y,x,z = rng.uniform(-.5,9.5,(5,n))
        w = np.ones(n)
        seq = np.arange(n)//3
        for d in (1,3,5):
            out,rule,log = assess(u,v,v,y,w,seq,6.,d,(x,z,z))
            issued = Rule.restore(json.loads(json.dumps(rule.export())))
            p = issued.issue(x,z)
            np.testing.assert_array_equal(p,out["P82"])
            np.testing.assert_array_equal(p,out["graph"])
            a = out["prior"]
            cap = d/5.*np.maximum(abs(a-x),abs(a-z))
            self.assertTrue((abs(p-a)<=cap+1.e-12).all())
            self.assertTrue((abs(p-y)-abs(a-y)<=cap+1.e-12).all())
            self.assertLessEqual(log["fit"],log["baseline"]+1.e-10)
            for rate in (0.,.01,.5,.9):
                xx,zz = p+rate*(x-p),p+rate*(z-p)
                np.testing.assert_allclose(issued.issue(xx,zz),p,atol=2.e-13)
            high = issued.issue(x+.25,z+.25)
            self.assertTrue(((high>=p-1.e-12)&(high<=p+.25+1.e-12)).all())
            np.testing.assert_allclose(issued.issue(x[:2],z[:2]),p[:2])

    def test_identical_and_labels(self):
        x = np.arange(8.)
        args = (x,x,x,np.ones(8),x,5.)
        np.testing.assert_array_equal(fit(*args,1)[0].issue(x,x),x)
        with self.assertRaises(ValueError):
            fit(*args,2)
        with self.assertRaises(ValueError):
            Rule(3,fit(*args,1)[0].value)
