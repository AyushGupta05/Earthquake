import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import grid_transfer as tr


class TestGridTransfer(unittest.TestCase):
    def test_roles_and_no_test_labels(self):
        rng = np.random.default_rng(6827)
        n = 289
        x = np.arange(n)
        y = rng.normal(size=n)
        prob = [rng.random((n, 101)) for _ in range(3)]
        train, cal, test = np.split(x, [150, 276])
        yy = y.copy()
        yy[test] = -1.e4
        with threadpool_limits(1):
            for sign in (1, -1):
                def issue(z):
                    return tr.trial(prob, sign, .95, z, train, cal, test, x, 3911, 3)
                (_, _, _, a), info = issue(y)
                (_, _, _, b), other = issue(yy)
                self.assertEqual(set(a), set(tr.METHODS))
                for name in a:
                    np.testing.assert_array_equal(a[name], b[name])
                self.assertEqual(info["fraction"], other["fraction"])
                self.assertEqual(info["cal_high"], other["cal_high"])
        with self.assertRaises(ValueError):
            tr.trial(prob, 1, .95, y, train, cal, cal, x, 3911, 3)

    def test_summary(self):
        loss = dict.fromkeys(tr.METHODS, np.array([1., 2., 3.]))
        loss["P248"] = np.array([1., 1.5, 1.5])
        mask = np.array([False, False, True])
        flags = dict.fromkeys(loss, mask)
        runs = [(s, mask, loss, flags) for s in tr.REPEATS for _ in range(5)]
        with self.assertRaises(ValueError):
            list(tr.summarize(runs[1:]))
        a = pd.DataFrame(tr.summarize(runs)).assign(dataset="a", family="f",
                                                    direction="high", cut=.95)
        b = a.assign(dataset="b")
        scores = tr.compare(pd.concat([a, b], ignore_index=True))
        main = scores[scores.method == "P248"]
        self.assertTrue(main.both_repeat.all() and main.band.all())
        self.assertTrue((main.d_tail_P153 == -1.5).all())
        self.assertFalse(scores[scores.method == "reference"].both.any())
        summary = tr.tables(scores)
        np.testing.assert_allclose(summary["deletion"].d_high, -1.5)
        with self.assertRaises(ValueError):
            tr.compare(a.iloc[1:])

    def test_missing(self):
        mask = np.array([False])
        loss = dict.fromkeys(tr.METHODS, np.array([.2]))
        flags = dict.fromkeys(loss, mask)
        z = list(tr.summarize([(s, mask, loss, flags) for s in tr.REPEATS for _ in range(5)]))
        self.assertTrue(np.isnan(z[0]["tail_mae"]))
        self.assertEqual(z[0]["n_high"], 0)


if __name__ == "__main__":
    unittest.main()
