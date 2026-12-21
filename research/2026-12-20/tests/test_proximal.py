import itertools
import json
import unittest

import numpy as np

from experiments.proximal import LOW,HIGH,Potential,solve,train,ladder
from experiments.prox_risk import constant,premium,experiment


class PotentialTest(unittest.TestCase):
    def test_exact_cuts(self):
        rng = np.random.default_rng(91)
        t = np.array([0.,.35,.7,1.])
        for rep in range(12):
            a = rng.integers(0,4,3)*.41
            b = a+rng.integers(1,4,3)*.72
            w = rng.random(3)+.2
            y = a+(b-a)*rng.uniform(-1.,2.,3)
            q = a+.35*(b-a)
            if rep%2:
                y[:2] = a[0],b[1]
            beta = (rep%3)/4.
            x = solve(a,b,y,w,t,q,beta)
            z = ladder(a,b,t)
            grid = np.unique(np.r_[LOW,HIGH,y.clip(a,b),q,z.ravel()])
            c = np.array(list(itertools.combinations_with_replacement(grid,len(t)-1)))[:,::-1]
            p = np.maximum(a,np.minimum(z[None,:,1:],c[:,None,:]).max(2))
            loss = ((abs(p-y)+beta*abs(p-q))*w).sum(1)
            opt = c[loss<=loss.min()+1.e-10]
            np.testing.assert_allclose(x.left,opt.min(0),atol=1.e-11)
            np.testing.assert_allclose(x.right,opt.max(0),atol=1.e-11)
            self.assertAlmostEqual(x.gain,np.dot(abs(a-y)+beta*abs(a-q),w)-loss.min(),places=10)

    def test_invariance(self):
        rng = np.random.default_rng(56)
        a,b,y = rng.uniform(0.,6.,(3,125))
        model = train(a,b,y,np.ones_like(a),.412,.1,7)
        restored = Potential.restore(json.loads(json.dumps(model.export())))
        x,z = rng.uniform(LOW,HIGH,(2,4096))
        l,h = model.extremes(x,z)
        mean = restored.predict(x,z)
        np.testing.assert_array_equal(l+.5*(h-l),mean)
        positive = rng.random(len(x))
        for j,p in enumerate((l,h)):
            for step in (.01,.5,.9,1.):
                new = model.extremes(p+step*(x-p),p+step*(z-p))[j]
                np.testing.assert_allclose(new,p,atol=4.e-14,rtol=0.)
            xx,zz = np.minimum(x+positive,HIGH),np.minimum(z+positive,HIGH)
            changed = model.extremes(xx,z)[j]
            self.assertTrue((changed>=p-1.e-13).all())
            self.assertTrue((model.extremes(xx,zz)[j]<=p+positive+1.e-13).all())
            self.assertTrue(((np.minimum(x,z)<=p)&(p<=np.maximum(x,z))).all())

    def test_ties_and_absent_orientation(self):
        u = np.array([1.,2.])
        model = train(u,u,u,np.ones(2),0.,0.,4)
        np.testing.assert_equal(model.predict(u,u),u)
        for v,w in ((u,u+1.),(u+1.,u)):
            x,y = model.extremes(v,w)
            np.testing.assert_equal(x,u)
            np.testing.assert_equal(y,u+1.)
        with self.assertRaises(ValueError):
            model.predict(np.array([12.]),np.array([1.]))
        with self.assertRaises(ValueError):
            train(u,u,u,np.ones(2),1.1,0.)

    def test_prices(self):
        a = np.array([1.,2.,3.])
        b,y,w = a+1.,a+2.,np.array([1.,2.,4.])
        seq = np.array(["one","one","two"])
        p,beta,log = premium(a,b,y,w,seq,5.)
        self.assertAlmostEqual(log["scale"],5.)
        np.testing.assert_allclose(p,[1.,2.,9.])
        self.assertEqual(beta,.5)
        self.assertAlmostEqual(constant(a,b,y,w,.4,.1),1.)
        result,model,_ = experiment(a,b,a,y,w,seq,5.,.6,.4,(b,a,a))
        np.testing.assert_equal(result["P79"],model.predict(b,a))
        np.testing.assert_equal(result["P79"],[model.predict([i],[j])[0] for i,j in zip(b,a)])
        self.assertEqual(premium(a,b,y,w,seq,8.)[2]["eta"],0.)
        with self.assertRaises(ValueError):
            premium(a,b,y,-w,seq,5.)

    def test_cluster_sign_bound(self):
        # Finite supremum on every combination of two cluster signs.
        x = np.array([2.,3.,.5,2.2])
        z = np.array([.5,1.5,3.,2.1])
        y = np.array([.9,2.,1.9,9.])
        group = np.array([0,1,0,0])
        cand = list(itertools.combinations_with_replacement(np.arange(5.),2))
        low,high = np.minimum(x,z),np.maximum(x,z)
        paths = ladder(low,high,np.array([.5,1.]))
        outputs = []
        for up,down in itertools.product(cand,repeat=2):
            c = np.where((x<z)[:,None],up,down)[:,::-1]
            outputs.append(np.maximum(low,np.minimum(c,paths).max(1)))
        delta = abs(np.array(outputs)-y)-abs(x-y)
        best = np.mean([(delta*np.array(e)[group]).sum(1).max()
                        for e in itertools.product([-1,1],repeat=2)])
        _,_,stats = premium(x,z,y,np.ones(4),group,10.)
        self.assertLessEqual(best,stats["up_norm"]+stats["down_norm"])


if __name__=="__main__":
    unittest.main()
