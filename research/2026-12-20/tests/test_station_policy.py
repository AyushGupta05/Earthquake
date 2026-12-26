import copy
import unittest
from types import SimpleNamespace

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.station_trees import Forest,pack,build
from experiments.station_policy import FieldRules,Local,site_name,policy
from experiments.local_direction import Basis


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_exported_trees(self):
        rng=np.random.default_rng(251)
        x=rng.normal(size=(240,4))
        with threadpool_limits(limits=1):
            for loss in ("squared_error","absolute_error"):
                for v in [rng.normal(size=len(x)),np.ones(len(x))]:
                    model=HistGradientBoostingRegressor(max_iter=6,loss=loss,random_state=11).fit(x,v)
                    pars=pack(model)
                    tests=rng.normal(size=(67,4))
                    for i,(j,s,_,_) in enumerate(pars["nodes"][:67]):
                        if j>=0:
                            tests[i,j]=s
                    for fast in (False,True):
                        wrapper=Forest(pars,fast)
                        np.testing.assert_allclose(model.predict(tests),wrapper.predict(tests),
                                                   atol=1.e-14,rtol=1.e-14)
                        with self.assertRaises(ValueError):
                            wrapper.predict(tests[:,:-1])
                    altered=copy.deepcopy(pars)
                    altered["nodes"][0]=[0,.5,0,0]
                    with self.assertRaises(ValueError):
                        Forest(altered)

    def test_local(self):
        p=np.array([4.,4.])
        basis=Basis(dict(sensor=np.zeros((2,2))),p,np.ones(2),np.ones(2)*.9,5.)
        a=dict(loc=[0.,0.],scale=[1.,1.],weights=[.1,0.,0.],grid=0,
               mean=.1,high=.1,sites=["1/HH"],reversible=[.2],supervised=[-.2])
        local=Local(a,5.)
        known=local.predict(basis,[site_name(1,"HH"),site_name(1,"HN")],False)
        np.testing.assert_allclose(known["P43"],[4.075,4.025])
        np.testing.assert_allclose(known["P43_label"],[3.975,4.025])
        np.testing.assert_allclose(known["P45"],[3.975,4.025])
        self.assertNotIn("P43",local.predict(basis,None,False))
        self.assertIn("P43_three_base",local.predict(basis,None,True))

    def test_input_contract(self):
        dummy=SimpleNamespace(tag="cwa",fold=2)
        with self.assertRaises(ValueError):
            FieldRules.forecast(dummy,SimpleNamespace(rules=dummy),None,None,None,1,None)
        with self.assertRaises(ValueError):
            policy({"threshold":[1.],"tie":[1.1]})


if __name__=="__main__":
    unittest.main()
