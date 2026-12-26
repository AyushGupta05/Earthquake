"""P137. Stress the two endpoints, linked floor and reconstructed site policy."""
import unittest
import numpy as np

from experiments.trim_audit import predictions
from experiments.trim_vote import fit,apply,offsets


class TestTrimVote(unittest.TestCase):
    def test_complete_conflict(self):
        p = np.full((2,3),4.)
        e = p-1.
        a,z = fit([6.,7.],[1.,1.],p,e,6.,[1,2],.4)
        self.assertEqual(z["g"],0.)
        self.assertEqual(z["path"],1.)
        self.assertEqual(a["P137"],(1.,0.))
        self.assertEqual(a["P137_site"],(1.,.4))
        self.assertAlmostEqual(a["P66"][0],.16)
        self.assertEqual(a["reflected"],(1.,0.))
        self.assertEqual(fit([6.,7.],[1.,1.],p,p+1.,6.,[1,2],0.)[0]["P137"],(1.,0.))
        empty,_ = fit([3.,5.],[1.,1.],p,e,6.,[1,2],0.)
        for key in ("P137","reflected","floor_sign","floor_sequence","floor_linear"):
            self.assertEqual(empty[key],(0.,0.))

    def test_link_matters(self):
        p = np.array([[3.,3.,2.]])
        a,z = fit([6.],[2.],p,[[2.,4.,2.]],6.,[1],.6)
        self.assertAlmostEqual(z["h"],.5)
        self.assertAlmostEqual(z["g"],1./3.)
        self.assertAlmostEqual(z["path"],1.)
        self.assertAlmostEqual(a["floor_sign"][0],1./3.)
        self.assertAlmostEqual(a["floor_separate"][0],1./3.)
        self.assertAlmostEqual(a["P137"][0],1.)
        self.assertAlmostEqual(a["P137_site"][1],.6)

    def test_saved_correction_replay(self):
        compact = dict(catalogue="dummy",fold=0,t=6,g=0.,
                       seconds={str(d):dict(sites=["a"],moves=[d*.02]) for d in (1,3,5)})
        sites = np.array(["a","b"])
        u = np.full((2,3),4.)
        v = u+.5
        off = np.array([[.02,.06,.1],[0.,0.,0.]])
        np.testing.assert_allclose(offsets(compact,sites),off)
        data = dict(p=u,e=u-1.,w=[1.,1.],y=[6.,6.],sequence=[0,1])
        reference = dict(P58=u,P66=u+.25*(v-u)+.5*off)
        args = ("dummy",0,6,compact,.5,data,sites,u,v,reference)
        out,info = predictions(*args)
        np.testing.assert_array_equal(out["P137"],v)
        np.testing.assert_allclose(out["P137_site"],v+.5*off)
        self.assertAlmostEqual(info["P66_error"],0.)
        reference["P66"] += .01
        with self.assertRaises(AssertionError):
            predictions(*args)

    def test_current_prefix_only(self):
        u = np.arange(12.).reshape(4,3)
        v = np.cos(u)
        off = np.sin(u)
        whole = apply(u,v,off,(.33,.12))
        for j in range(3):
            np.testing.assert_array_equal(whole[:,j],
                apply(u[:,j],v[:,j],off[:,j],(.33,.12)))
        with self.assertRaises(ValueError):
            apply(u,v,off,(1.1,0.))
        with self.assertRaises(ValueError):
            apply(u,v[:,1],off,(.2,.7))
        with self.assertRaises(ValueError):
            fit(np.ones(4),np.ones(4),u,v,1.,np.zeros(4,dtype=int),-1.)


if __name__ == "__main__":
    unittest.main()
