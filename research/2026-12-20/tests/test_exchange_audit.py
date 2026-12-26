from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.exchange_audit import fitted, forecast, references
from experiments.exchange_policy import MAIN, CHECKS
from experiments.fresh_split import Assignment
from experiments.spectral import NAMES
from experiments.yardstick_audit import fold_fit


class TestExchangeAudit(unittest.TestCase):
    def test_selected_check_and_order(self):
        rng = np.random.default_rng(13)
        n,m = 171,23
        idx = rng.permutation(n+m)
        role = Assignment(0,4,np.arange(500,600),idx[:n],np.ones(n),idx[n:],n,100)
        def bank(k):
            return rng.random((k,3,101)),rng.normal(4.,1.,(k,3)),rng.normal(4.,1.,(k,3))
        train,test = bank(n),bank(m)
        y,group = rng.uniform(0.,4.9,n),np.arange(n)//3
        local = tuple(rng.normal(size=shape) for shape in
                      ((n+m,4),(n+m,3,len(NAMES)),(n+m,8)))
        args = "stead",role,train,test,local,y,group,2
        with threadpool_limits(1):
            out,logs = fitted(*args,batch=7)
            expected,_ = fold_fit(*args,batch=15)
        for name in CHECKS:
            np.testing.assert_allclose(out[name],expected[name],rtol=0.,atol=1.e-10)
        self.assertEqual(set(out),set((*MAIN,*CHECKS)))
        self.assertEqual(len(logs),len(MAIN))
        self.assertTrue(all(z["high_n"]==0 and z["seconds"]==5 for z in logs))
        with self.assertRaises(ValueError):
            fitted(*args,batch=0)
        with self.assertRaisesRegex(ValueError,"overlapping earthquake"):
            forecast("stead","pilot",{"mix":test[1]},np.zeros(n+m),np.ones(n+m),local,
                     [(role,np.arange(m),train,test)])

    def test_reference_alignment(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            base = root/"stead"
            base.mkdir()
            saved = root/"yardstick"/"archive"/"stead"
            saved.mkdir(parents=True)
            a = np.arange(6.).reshape(2,3)
            refs = dict(mix=a,P58=a+1.)
            np.savez(base/"compact_prefix.npz",**refs,P58_tilt=a,P58_half=a)
            np.savez(base/"connections_prefix.npz",**refs,P66=a,ordinary=a)
            np.savez(saved/"selected.npz",**{k:a for k in CHECKS})
            result = references(root,"stead","archive",refs)
            self.assertTrue(set(CHECKS)<=result.keys())
            with self.assertRaises(AssertionError):
                references(root,"stead","archive",dict(refs,mix=a[::-1]))
