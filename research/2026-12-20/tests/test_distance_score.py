import unittest
import numpy as np
import torch

from experiments import distance_score as ds


class DistanceScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.g = ds.Grid(5.)
        self.rng = np.random.default_rng(9)

    def test_split(self):
        y = np.r_[[-1., 4.905, np.nextafter(5., 0.), 5., np.nextafter(5., 6.), 9.],
                  self.rng.uniform(-1., 9., 20)]
        x, c = self.g.nodes, self.g.cut
        z = self.g.target(y)
        self.assertEqual(z[3, c], 1.)
        self.assertEqual(z[2, c], 0.)
        for ratio in (1., 16.):
            cost = abs(x[:, None]-x)*(1.+(ratio-1.)*(np.arange(len(x))[:, None] >= c))
            true = abs(y[:, None]-x)*(1.+(ratio-1.)*(y[:, None] >= 5.))
            np.testing.assert_allclose(np.einsum("ij,jk->ik", z, cost), true, atol=1.e-12)
        with self.assertRaises(ValueError):
            self.g.target(np.array([9.5]))
        with self.assertRaises(ValueError):
            ds.Grid(5.05)

    def test_exact_score(self):
        x, c = self.g.nodes, self.g.cut
        u = self.rng.normal(size=(4, len(x)))
        p = torch.tensor(u).softmax(1).numpy()
        y = np.array([4.976, 5., 6.9, -1.])
        z = self.g.target(y)
        h = np.arange(len(x)) >= c
        scale = np.array([1., .5, 1., 2.])
        def crps(mass, width):
            return (np.cumsum(mass-z, axis=1)[:, :-1]**2*width).sum(axis=1)
        def extra(f, w):
            a = (f*p*w).sum(axis=1)/(p*w).sum(axis=1)
            return (z*w*(a[:, None]-f)**2).sum(axis=1)
        w = 1.+3.*h
        f = (x-5.)/scale[:, None]
        base = crps(p, np.diff(x))
        weight = w*p/(p*w).sum(axis=1, keepdims=True)
        values = {"log":-(z*np.log(p)).sum(axis=1), "crps":base,
                  "outcome":base+.25*(z*w).sum(1)*crps(weight, np.diff(x)),
                  "threshold":crps(p, np.diff(x)*w[:-1]),
                  "signed":base+.25*extra(f, w),
                  "opposite":base+.125*(extra(f, w)+extra(f, 5.-w)),
                  "brier":base+4.*(p[:, c:].sum(1)-(y >= 5.))**2}
        for name, power in ds.POWERS.items():
            values[name] = base+.25*extra(abs(f)**power, w)
        self.assertEqual(set(values), set(ds.MODES))
        for mode, wanted in values.items():
            loss = ds.Loss(self.g, mode, torch.float64)
            logits = torch.tensor(u, requires_grad=True)
            actual = loss(logits, torch.tensor(z), torch.tensor(scale))
            np.testing.assert_allclose(actual.detach().numpy(), wanted, atol=1.e-12)
            actual.mean().backward()
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_median(self):
        x, c = self.g.nodes, self.g.cut
        p = self.rng.dirichlet(np.ones(len(x)), 17)
        p = np.vstack([p, self.g.target(np.array([-1., 4.99, 5., 9.])),
                       .5*self.g.target(np.array([-1.]))+.5*self.g.target(np.array([9.]))])
        ans = self.g.decisions(p)
        for j, ratio in enumerate(ds.RATIO):
            w = p*(1.+(ratio-1.)*(np.arange(len(x)) >= c))
            wanted = np.argmax(np.cumsum(w, axis=1) >= .5*w.sum(1, keepdims=True), axis=1)
            np.testing.assert_array_equal(ans[:, j], wanted)
        with self.assertRaises(ValueError):
            self.g.decisions(p*2.)

    def test_fits_are_reproducible(self):
        y = self.rng.uniform(3., 6., 120)
        w = self.rng.uniform(.2, 2., 120)
        x = self.rng.normal(size=(120, 5)).astype("f4")
        group = np.arange(120)//2
        data = (np.full_like(y, 5.), x)
        def fit():
            return ds.holdout(self.g, "distance", data, y, w, group, 3)
        p, net = fit()
        q, model = fit()
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(ds.predict(self.g, net, data),
                                      ds.predict(self.g, model, data))
        np.testing.assert_allclose(p.sum(1), 1.)
        self.assertTrue(np.any(p != ds.predict(self.g, net, data)))


if __name__ == "__main__":
    unittest.main()
