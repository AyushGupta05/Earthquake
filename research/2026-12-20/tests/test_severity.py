import itertools
import unittest
import numpy as np

from experiments.severity import Grid,adversary,decompose


class SeverityTests(unittest.TestCase):
    def test_all_steps_and_size_profiles(self):
        rng=np.random.default_rng(612)
        for _ in range(60):
            n=rng.integers(1,14)
            size=rng.choice([1,2,4,9,17,32],n)
            ev=np.repeat(np.arange(n),size)
            labels=rng.integers(-4,6,n).astype(float)
            labels[0]=5.
            y=labels[ev]
            x=rng.normal(size=len(ev))
            g=Grid.make(y,ev,2.)
            table,summary=g.run(x)
            idx=np.searchsorted(g.size,size[ev])
            ratio=g.size[:-1]/g.size[1:]
            profiles=[]
            for bits in itertools.product([0,1],repeat=len(g.size)-1):
                w=np.cumprod(np.r_[1.,np.where(bits,1.,ratio)])
                profiles.append(w[idx])
            gains=[]
            for row in table.itertuples():
                use=y>=row.cut
                scores=[np.average(x[use],weights=p[use]) for p in profiles]
                self.assertAlmostEqual(row.worst,max(scores))
                self.assertAlmostEqual(row.row,np.mean(x[use]))
                self.assertAlmostEqual(row.event,np.average(x[use],weights=1./size[ev[use]]))
                gains.extend(scores)
            self.assertAlmostEqual(max(gains),summary["worst_peak"])
            # Random priority increments mixing independently chosen profiles.
            blend=np.zeros_like(y)
            for q in table.cut:
                blend+=rng.random()*profiles[rng.integers(len(profiles))]*(y>=q)
            self.assertLessEqual(np.average(x,weights=blend),max(gains)+1.e-11)
        with self.assertRaises(ValueError):
            adversary([1,2,1],np.ones((1,3)),np.ones((1,3)))
        with self.assertRaises(ValueError):
            Grid.make(np.array([1.,2.]),np.array([0,0]),1.)

    def test_selection_and_scale(self):
        y=np.array([3.,4.,5.,5.,6.,7.])
        alt=np.array([np.nan,6.,4.,4.,6.,np.nan])
        event=np.array([0,1,2,2,3,4])
        ref=np.array([4.,4.,4.,6.,5.,6.])
        a=ref+.3
        z=decompose(y,alt,event,ref,a,5.)
        self.assertEqual((z["old_events"],z["new_events"],z["overlap_events"]),(2,2,1))
        self.assertAlmostEqual(z["new"],z["original"]+z["select_all"]+z["label_all"])
        self.assertAlmostEqual(z["matched_new"],z["high"]+z["select_high"]+
                               z["label_high"]+z["membership_high"])
        same=decompose(y,y,event,ref,a,5.)
        for name in ["select_all","label_all","select_high","label_high","membership_high"]:
            self.assertAlmostEqual(same[name],0.)
        with self.assertRaises(ValueError):
            decompose(y,alt,event,ref,a,8.)


if __name__=="__main__":
    unittest.main()
