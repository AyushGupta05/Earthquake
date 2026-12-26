import unittest

import numpy as np
from scipy.linalg import eigvalsh

from experiments.directional import descriptors,matrices,NAMES,CUTS,POWER


def scatter(x):
    u = x-x.mean(1,keepdims=True)
    return np.einsum("ik,jk->ij",u,u)


class DirectionTests(unittest.TestCase):
    def test_invariance_and_equivariance(self):
        rng = np.random.default_rng(108)
        for d in (1,3,5):
            x = rng.normal(size=(44,3,100*d))
            x[0] *= 0.
            x[1,2] = x[1,0]+x[1,1]
            x[2,1:] = 0.
            x[3:,0] *= .4
            z = descriptors(x,d)
            np.testing.assert_array_equal(z[:4,0],[0.,2.,1.,3.])
            keep = [i for i,s in enumerate(NAMES) if s not in (*POWER,"logvolume")]
            for a in (np.eye(3)*3.,np.array([[.34,.2,0.],[.9,2.,.1],[.5,.1,-.4]])):
                y = np.einsum("ij,bjk->bik",a,x)+rng.normal(size=(len(x),3,1))
                v = descriptors(y,d)
                np.testing.assert_allclose(z[:,keep],v[:,keep],rtol=1.e-8,atol=1.e-9)
                np.testing.assert_allclose(v[3:,1]-z[3:,1],np.log10(abs(np.linalg.det(a)))/3.)
            self.assertGreater(np.max(abs(v[:,2:17]-z[:,2:17])),.01)
            with self.assertRaises(ValueError):
                descriptors(x[:,:,:-1],d)

    def test_generalized_values(self):
        rng = np.random.default_rng(912)
        x = np.cumsum(rng.normal(size=(6,3,300)),axis=2)
        features = descriptors(x,3)
        for i,a in enumerate(x):
            total = scatter(a)
            pieces = [scatter(a[:,:n]) for n in range(30,300,30)]
            for f in (1,2,4,8,16,32):
                freq = np.fft.fft(a,axis=1,norm="ortho")[:,1:3*f+1]
                pieces.append(2.*np.einsum("ik,jk->ij",freq,freq.conj()).real)
            for s,c in zip(CUTS,pieces):
                lo = NAMES.index(s+"_min")
                np.testing.assert_allclose(features[i,lo:lo+3],eigvalsh(c,total),atol=1.e-11)
                self.assertAlmostEqual(features[i,NAMES.index("power_"+s)],np.trace(c)/np.trace(total))

    def test_joint_bounds_and_a_filter(self):
        rng = np.random.default_rng(444)
        x = rng.normal(size=(24,3,100))
        a = descriptors(x,1)
        b = matrices(x,1)[0]
        u = rng.normal(size=(250,3))
        u /= np.linalg.norm(u,axis=1,keepdims=True)
        t,f = b[:,:9].mean(1),b[:,9:].mean(1)
        for label,z in (("time",t),("freq",f),("sum",t+f),("diff",t-f)):
            direction = np.einsum("bi,nij,bj->nb",u,z,u)
            first = NAMES.index(label+"_min")
            self.assertTrue((a[:,first]<=direction.min(1)+1.e-11).all())
            self.assertTrue((a[:,first+2]>=direction.max(1)-1.e-11).all())
            self.assertTrue((a[:,first+3:first+5]>=-1.e-10).all())
        filtered = x.copy()
        filtered[:,1,1:] -= .9*x[:,1,:-1]
        other = descriptors(filtered,1)
        self.assertGreater(np.mean(abs(other[:,17:]-a[:,17:])),.001)

    def test_unavailable_samples_do_not_enter(self):
        rng = np.random.default_rng(830)
        x = rng.normal(size=(23,3,500))
        for d in (1,3):
            left = descriptors(x[:,:,:d*100],d)
            x[:,:,d*100:] = rng.normal(size=x[:,:,d*100:].shape)*100
            np.testing.assert_array_equal(left,descriptors(x[:,:,:d*100],d))
        with self.assertRaises(ValueError):
            descriptors(x,3)
        x[0,1,24] = np.nan
        with self.assertRaises(ValueError):
            descriptors(x,5)
