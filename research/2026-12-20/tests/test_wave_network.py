"""Matched training, one-view predictions and restricted amplitude-response tests."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from experiments import wave_design as wd
from experiments import wave_network as net
from experiments import wave_neural as jobs


class TestNeural(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1003)
        self.n = n = 85
        self.x = net.Input(tuple(rng.standard_normal((n, d*10, 10), dtype="f4") for d in net.TIMES),
                           rng.standard_normal((n, 8), dtype="f4"), rng.standard_normal((n, 3), dtype="f4"))
        self.y = rng.standard_normal(n)
        self.ids = np.arange(60)
        self.test = np.arange(70, n)
        self.groups = wd.Groups(self.ids[:48], np.tile([2, 4, 6], 4), rng.permutation(48))

    def test_packing_and_budget(self):
        checks = []
        for arm in wd.ARMS:
            order, n = net.packet_plan(self.ids, self.groups, arm)
            seen, mapping = [], {}
            for i, block in enumerate(net.block_batches(order, n, np.random.default_rng(28), 13)):
                for j in block.index.tolist():
                    mapping[j] = i
                self.assertEqual(block.size.sum(), len(block.index))
                seen.extend(block.index.tolist())
            self.assertEqual(sorted(seen), self.ids.tolist())
            starts = np.cumsum(n)-n
            for k, length in enumerate(n):
                members = order[starts[k]:starts[k]+length]
                self.assertEqual(len({mapping[r] for r in members}), 1)
            m = net.train(self.x, self.ids, self.y[self.ids], 19, "paired_loss",
                          self.groups, arm, epochs=1, batch=13)
            checks.append(m.trace["updates"])
        self.assertTrue(checks[0] == checks[1] == checks[2])

    def test_contrast_and_gradients(self):
        a = torch.tensor([1., 3., 11., 12., 13., -2.])
        h = torch.tensor([0., 1., 1., 0., 1., 7.], requires_grad=True)
        group = torch.tensor([0, 0, 1, 1, 1, 2])
        sizes = torch.tensor([2., 3., 1.])
        loss = net.nuisance_loss(a, h, group, sizes, 6, 2, True)
        expected = (np.var([1, 2]) + np.var([10, 12, 12])) / 2.
        self.assertAlmostEqual(loss.item(), expected, places=6)
        other = a + torch.tensor([20., -17., 30.])[group]
        self.assertAlmostEqual(net.nuisance_loss(other, h, group, sizes, 6, 2, True).item(),
                               expected, places=6)
        loss.backward()
        self.assertAlmostEqual(h.grad[-1].item(), 0.)
        self.assertAlmostEqual(h.grad[:2].sum().item(), 0.)
        self.assertAlmostEqual(h.grad[2:5].sum().item(), 0.)
        self.assertGreater(net.nuisance_loss(a, h, group, sizes, 6, 2, False).item(), 1.)

    def test_unequal_packet_gradients(self):
        # Identical group-level prediction error, different view counts.
        grads = []
        for n in (512, 256):
            theta = torch.tensor(1., requires_grad=True)
            group = torch.zeros(n, dtype=torch.long)
            size = torch.tensor([float(n)])
            a = torch.ones(n)
            shape = torch.tensor([-1., 1.]).repeat(n//2)
            aux = net.nuisance_loss(a, theta*shape, group, size, 768, 2, True)
            net.step_loss(theta*0., aux, n, 512).backward()
            grads.append(theta.grad.item())
        self.assertAlmostEqual(grads[0], grads[1], places=6)
        self.assertAlmostEqual(grads[0], .15, places=6)

    def test_persistence_and_deadline(self):
        m = net.train(self.x, self.ids, self.y[self.ids], 17, "paired_loss", self.groups, "pair", epochs=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            m.save(path)
            clone = net.Trained.restore(path)
            q = m.predict(self.x, self.test, 0)
            self.assertEqual(q.shape, (15, 35))
            self.x.tokens[2][:] = np.nan
            self.x.tokens[1][:] = np.nan
            self.x.a[:, 1:] = np.nan
            self.x.tokens[0][:70] = np.nan
            np.testing.assert_array_equal(clone.predict(self.x, self.test, 0), q)
            np.testing.assert_allclose(clone.predict(self.x, self.test[:1], 0), q[:1], atol=2.e-6)

    def test_amplitude_constraint(self):
        for mode in ("positive", "signed"):
            m = net.train(self.x, self.ids, self.y[self.ids], 875, mode, epochs=1)
            q = m.predict(self.x, self.test, 1)
            self.assertTrue((np.diff(q[:, :3], axis=1) > 0).all())
            if mode == "positive":
                self.assertTrue(((q[:, 3] >= 0.) & (q[:, 3] <= 2.)).all())
            self.x.a[self.test, 1] += .75
            r = m.predict(self.x, self.test, 1)
            np.testing.assert_allclose(r[:, :3]-q[:, :3], np.repeat(.75*q[:, 3:], 3, axis=1), atol=1.e-6)
            if mode == "signed":
                torch.nn.init.constant_(m.net.scalar.weight, 0.)
                torch.nn.init.constant_(m.net.scalar.bias, -1.)
                self.assertTrue((m.predict(self.x, self.test, 1)[:, 3] < 0.).all())

    def test_inner_assignment(self):
        class Dummy:
            def __init__(self, k):
                self.k = k

            def predict(self, source, ix, j):
                return np.full((len(ix), 4), self.k, dtype="f4")
        s = wd.Sample(101, "full", self.ids, np.arange(60, 70), self.test, np.ones(10), self.ids%3)
        z = jobs.b_features([Dummy(k) for k in range(3)], self.x, s, 0)
        np.testing.assert_array_equal(z[:60, 0], s.block)
        np.testing.assert_array_equal(z[60:], 1.)


if __name__ == "__main__":
    unittest.main()
