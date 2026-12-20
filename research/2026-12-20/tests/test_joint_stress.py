import unittest
import numpy as np

from experiments.joint_stress import bracket,measure,check_sorted,profile,Grid
from experiments.revision_core import build,Revision


class JointStressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_brackets(self):
        def to(r):
            return lambda z:dict(all=z,high=z-r,peak=max(z,z-r),passed=z<r)
        for radius in (0.,.01,.025,.051,.19,.2,.21):
            query=to(radius)
            out=bracket({0.:query(0.)},query)
            if radius==0.:
                self.assertEqual(out["state"],"failed_nominal")
            elif radius>.2:
                self.assertEqual(out["state"],"passes_at_cap")
            else:
                self.assertLess(out["lower"],radius)
                self.assertGreaterEqual(out["upper"],radius)
                self.assertLessEqual(out["upper"]-out["lower"],.0005)
        with self.assertRaises(ArithmeticError):
            check_sorted({0.:to(.1)(.2),.2:to(.1)(.1)})

    def test_nominal(self):
        rng=np.random.default_rng(22)
        n=np.array([10,1,2,3,1])
        e=np.repeat(np.arange(len(n)),n)
        y=np.array([4.,5.2,5.,4.3,3.5])[e]
        law=Revision(y,e,np.ones_like(y),n[e],5.,0.)
        grid=Grid.make(y,e,5.)
        r=y+rng.normal(0.,.1,len(y))
        points,limits=measure(law,y,r,grid,y,True)
        self.assertTrue(points[0]["passed"])
        self.assertEqual(points[0]["all_events"],len(n))
        self.assertEqual(points[0]["high_events"],2)
        self.assertEqual(limits["state"],"bracketed")
        for p in points:
            m=Revision(y,e,np.ones_like(y),n[e],5.,p["radius"]).evaluate(y,r)
            np.testing.assert_allclose(m.value,[p["all"],p["high"],p["peak"]])
        self.assertFalse(profile(law,r,r,.01)["passed"])


if __name__=="__main__":
    unittest.main()
