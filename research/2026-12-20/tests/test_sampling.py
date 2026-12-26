import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.active import Grid, slope, step_from_draws, log_wealth
from experiments.unseen import choose_step, probabilities, deviation, margins
from experiments.frontier import lower_hull, wmed
from experiments.projection import UniformBins
from experiments.evaluate import tilt


class SamplingTests(unittest.TestCase):
    def test_slope_identity_and_monotonicity(self):
        rng = np.random.default_rng(41)
        y,r = rng.normal(size=(2,90))
        d = rng.uniform(0.,1.,len(y))
        y[15:27] = r[15:27]
        d[:6] = 0
        last = slope(y,r,d,0.)
        for s in np.linspace(.01,1,41):
            b = slope(y,r,d,s)
            np.testing.assert_allclose(s*b,abs(y-r-s*d)-abs(y-r),atol=2.e-15)
            self.assertTrue((b+1.e-12>=last).all())
            last = b

    def test_grid_mass_and_adaptive_step(self):
        rng = np.random.default_rng(23)
        r = rng.uniform(.1,3.,200)
        a = r+.8
        y = r+.30
        g = Grid.from_population(y,r,a,np.arange(200)//2,2.,np.linspace(0.,1.,51))
        sample = g.draw(500,3,1234)
        k = g.select(sample,.05)
        s = step_from_draws(lambda x:slope(y,r,a-r,x)[np.repeat(0,500)]/.8)
        self.assertTrue(np.allclose(k, np.floor(s*50)))
        self.assertGreater(s,.65)
        self.assertLess(s,.75)
        for x, value in zip(g.steps, g.score):
            self.assertAlmostEqual(x*np.sum(g.mass*value),np.sum(abs(r+x*(a-r)-y)-abs(r-y)))
        self.assertEqual(step_from_draws(lambda x:np.ones(500)),0.)
        self.assertEqual(step_from_draws(lambda x:-np.ones(500)),1.)

    def test_wealth_at_null_exact_small_population(self):
        z = np.array([-.5,1.])
        p = np.array([2/3,1/3])
        draws = np.array(list(itertools.product(range(2),repeat=6)))
        prob = p[draws].prod(1)
        wealth = np.exp(log_wealth(z[draws]))
        self.assertAlmostEqual(np.sum(prob*wealth),1.,places=12)

    def test_movement_design_and_unseen(self):
        m = np.array([1000,10,.01,40,3,2])
        p = probabilities(m,.3)
        self.assertAlmostEqual(p.sum(), .3*len(m))
        self.assertEqual(p[0],1.)
        np.testing.assert_allclose(p[p<1]/m[p<1],p[1]/m[1])
        p = np.full(5000,.5)
        r = np.zeros(2500)
        b = margins(np.ones(len(p)),p,.01)
        step = choose_step(r+.34,r,r+1,p[:2500],b.total)
        self.assertTrue(.55<step<.68)
        self.assertEqual(choose_step(r,r,r+1,p[:2500],b.total),0.)
        self.assertEqual(choose_step([],[],[],[],1.),0.)

    def test_chernoff_exhaustive_two_sided_nuisance(self):
        p = np.array([1.,.7,.3,.5,.23,.16,.9,.4,.12])
        b = np.arange(len(p))+.4
        d = deviation(p,b,.1)
        draws = np.array(list(itertools.product([0,1], repeat=len(p))))
        prob = np.where(draws,p,1-p).prod(1)
        for signs in [np.sign(p-.5), np.ones(len(p)), (-1.)**np.arange(len(p))]:
            v = np.sum((p-draws)*signs*b,axis=1)
            self.assertLessEqual(prob[v>d].sum(),.1)
        self.assertEqual(deviation(np.ones(10),np.arange(10),.1),0.)

    def test_regular_grid_and_hull_against_linear_program(self):
        rng = np.random.default_rng(1291)
        f = UniformBins(rng.random((72,101)))
        ratios = np.array([.4,1.,2.,5.,8.,1024.])
        matrix = wmed(f,4.95,ratios)
        for j, ratio in enumerate(ratios):
            np.testing.assert_allclose(matrix[:,j],tilt(f,5,ratio),atol=1.e-10)
        for _ in range(6):
            x,y = rng.normal(size=(2,32))
            x[:8] = x[-1]
            h = lower_hull(x,y)
            for budget in np.linspace(min(x),max(x),7):
                opt = linprog(y,A_ub=x[None],b_ub=[budget],A_eq=np.ones((1,len(x))),b_eq=[1.])
                self.assertTrue(opt.success)
                self.assertAlmostEqual(opt.fun,np.interp(budget,x[h],y[h]),places=9)


if __name__ == "__main__":
    unittest.main()
