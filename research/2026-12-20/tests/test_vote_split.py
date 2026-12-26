import unittest
import numpy as np
from experiments.vote_split import coefficients, groups, additional, regret, median_weights


class SplitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(238)
        self.x = [rng.normal(size=(16,3)) for _ in range(4)]
        self.y = rng.normal(size=16)
        self.seq = np.arange(16)//2

    def test_no_self_dependencies(self):
        for mode in ("one","half"):
            g = groups(self.seq,1,mode)
            for i in range(g.max()+1):
                selected = i==g
                modified = self.y.copy()
                modified[selected] = 1000.
                a,b,c = coefficients(self.y,0.,g,*self.x)
                u,v,w = coefficients(modified,0.,g,*self.x)
                self.assertEqual(b[i],(~selected).sum())
                self.assertEqual(c[i],w[i])
                for key in a:
                    np.testing.assert_allclose(a[key][i],u[key][i])
                if mode=="half":
                    a,b = [additional(y,0.,g,*self.x[:2],self.x[:3]) for y in (self.y,modified)]
                    for key in a:
                        np.testing.assert_allclose(a[key][i],b[key][i])

    def test_single_block(self):
        key = np.zeros(16,int)
        x,n,h = coefficients(self.y,0.,key,*self.x)
        self.assertEqual(h[0],0)
        self.assertEqual(n[0],0)
        for k,v in {**x,**additional(self.y,0.,key,*self.x[:2],self.x[2:])}.items():
            self.assertTrue(np.isnan(v).all(),k)

    def test_optimizers(self):
        u,v = self.x[:2]
        high = self.y>0.
        truth = self.y[:,None]
        def risk(x):
            e = abs(x-truth)
            return np.stack([e.mean(0),e[high].mean(0)])
        best = np.minimum.reduce([risk(r) for r in self.x])
        f = lambda a:(risk(u+a*(v-u))/best).max()
        a = regret(self.y,high,u,v,self.x)
        candidates = np.linspace(0.,1.,101)
        self.assertLessEqual(f(a),min(map(f,candidates))+1.e-9)
        w = np.linspace(0.,3.,len(u))
        b = median_weights(self.y,u,v,w)
        error = lambda a: (abs(u+a*(v-u)-truth)*w[:,None]).sum()
        self.assertLessEqual(error(b),min(map(error,candidates))+1.e-9)
