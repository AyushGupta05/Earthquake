import unittest

import numpy as np
import torch
from scipy.special import logsumexp

from experiments import decision_models as m


class MatchedTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_systematic_design(self):
        np.testing.assert_array_equal(m.resample(np.ones(10), 11), np.arange(10))
        w = np.array([.5, .3, .1, .1])
        frequencies = np.mean([np.bincount(m.resample(w, k), minlength=4)/len(w)
                               for k in range(2000)], axis=0)
        np.testing.assert_allclose(frequencies, w, atol=.01)
        with self.assertRaises(ValueError):
            m.resample(np.array([1.,0.]), 10)

    def test_lds_and_binning(self):
        y = np.array([-2., -2., -1., 0.])
        b = m.bins(y)
        np.testing.assert_array_equal(b, [0,0,50,99])
        np.testing.assert_array_equal(m.bins(np.ones(4)), np.zeros(4))
        w = m.lds(b)
        self.assertAlmostEqual(w.mean(), 1.)
        self.assertAlmostEqual(w[2]/w[0], 2.**.5)
        self.assertAlmostEqual(w[-1], w[-2])

    def test_bmc_exact_loss_and_gradients(self):
        a = torch.tensor([-.75, .5, 1.2, 1.6], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([0., 1., .2, 1.], dtype=torch.float64)
        s = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
        loss = m.bmc(a, y, s)
        x, t = a.detach().numpy(), y.numpy()
        score = -(x[:, None]-t[None, :])**2/.32
        logz = logsumexp(score, axis=1)
        self.assertAlmostEqual(loss.item(), .32*np.mean(logz-np.diag(score)))
        p = np.exp(score-logz[:, None])
        loss.backward()
        np.testing.assert_allclose(a.grad, 2.*((p*t).sum(1)-t)/4., atol=1.e-11)
        calculated = .32*(-2./.4)*np.mean((p*score).sum(1)-np.diag(score))
        self.assertAlmostEqual(s.grad.item(), calculated)
        with self.assertRaises(ValueError):
            m.bmc(a[:, None], y, s)

    def test_fds_reflection_and_ema(self):
        stats = m.Moments(2)
        z = torch.tensor([[1., 2.], [3., 2.], [4., 1.]])
        b = torch.tensor([0,0,1])
        self.assertIs(stats.apply(z, b), z)
        stats.update(z, b)
        np.testing.assert_allclose(stats.mean[:2], [[2.,2.],[4.,1.]])
        np.testing.assert_allclose(stats.var[:2], [[2.,0.],[0.,0.]])
        k = m.KERNEL
        expected = (1.-2.)*np.sqrt((k[2]*2.+2.*k[0])/2.)+k[2]*2.+k[1]*8.
        self.assertAlmostEqual(float(stats.apply(z, b)[0,0]), expected, places=6)
        torch.testing.assert_close(stats.apply(z, b)[:,1], z[:,1])
        stats.update(z+10., b)
        np.testing.assert_allclose(stats.mean[:2], [[3.,3.],[5.,2.]], atol=1.e-6)

    def test_each_score_and_out_of_sample_path(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(281, 4))
        y = x[:, 3]+1.
        for anchored in (True, False):
            base = x[:, 2] if anchored else None
            data = m.sample(x, y, np.ones(len(y)), base, 501)
            for name in m.LOSSES:
                net, noise = m.fit(data, name, 501, epochs=2)
                pred = m.predict(net, data, x, base)
                self.assertTrue(np.isfinite(pred).all())
                if name == "bmc":
                    self.assertGreaterEqual(noise, .00999999)
                else:
                    self.assertIsNone(noise)
                other, _ = m.fit(data, name, 501, epochs=2)
                np.testing.assert_array_equal(pred, m.predict(other, data, x, base))
                one = m.predict(net, data, x[:1], base[:1] if anchored else None)
                np.testing.assert_allclose(pred[:1], one, atol=1.e-6, rtol=0.)
