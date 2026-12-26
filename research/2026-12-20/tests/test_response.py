import unittest
import numpy as np
import torch

from experiments.response import ResponseHead, training_prior, FAMILIES, response


class ResponseTests(unittest.TestCase):
    def test_response_slopes_and_anchor(self):
        m = torch.linspace(-1., 10., 111, dtype=torch.float64)
        b, k, f = .75, torch.tensor(5.,dtype=torch.float64), .2
        g = response(m,b,f,k)
        self.assertAlmostEqual(g[45].item(),0.,places=10)
        s = torch.diff(g)/torch.diff(m)
        self.assertGreater(s.min(), b*f-1.e-9)
        self.assertLess(s.max(), b+1.e-9)
        self.assertLess(torch.diff(s).max(),1.e-9)
        torch.testing.assert_close(response(m,b,1.,k),b*(m-3.5))

    def test_odds_and_nuisance_invariance(self):
        torch.manual_seed(131)
        z, a = torch.randn(9,15), torch.randn(9)-6.
        dur = torch.arange(3).repeat(3)
        prior = training_prior(np.linspace(0.,6.,1000))
        for kind in FAMILIES:
            net = ResponseHead(15,prior,kind).double()
            x = net(z.double(),a.double(),dur)
            y = net(z.double(),a.double()+.75,dur)
            for lo,hi in [(30,55),(70,80),(31,32)]:
                odds = (y.logp-x.logp)[:,hi]-(y.logp-x.logp)[:,lo]
                theory = .75*(x.loc[:,hi]-x.loc[:,lo])/x.scale[:,0].square()
                torch.testing.assert_close(odds,theory,atol=1.e-10,rtol=1.e-10)
                self.assertGreater(odds.min(),0.)
                # Any amplitude-independent response bias drops out.
                scale = torch.randn_like(x.logp)
                u, v = [(t.logp+scale).log_softmax(-1) for t in [x,y]]
                torch.testing.assert_close((v-u)[:,hi]-(v-u)[:,lo],odds)
            if kind=="clock":
                self.assertAlmostEqual((x.knee[2]-x.knee[0]).item(), 2*np.log10(5), places=5)
            else:
                self.assertEqual((x.knee[2]-x.knee[0]).item(), 0.)
            self.assertTrue((y.p.cumsum(1)<=x.p.cumsum(1)+1.e-10).all())
            x.losses(torch.linspace(-1.,10.,9)).sum().backward()
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))

    def test_prior_and_normalization(self):
        prior = training_prior([1.,1.1,2.,4.9])
        self.assertTrue(torch.isfinite(prior).all())
        self.assertAlmostEqual(prior.exp().sum().item(),1.,places=6)
        net = ResponseHead(5,prior,"clock")
        f = net(torch.zeros(3,5),torch.full((3,),-6.),torch.arange(3))
        edges = torch.arange(-5,97).float()/10-.05
        pp = torch.diff(f.cdf(edges),dim=1)
        self.assertEqual(pp.shape,(3,101))
        torch.testing.assert_close(pp,f.p,atol=2.e-5,rtol=1.e-5)


if __name__ == "__main__":
    unittest.main()
