"""P41. Select a fixed deterministic rule against label and sampling uncertainty."""
import numpy as np
from experiments.profile_stops import optimize
from experiments.revision_core import Revision
from experiments.robust_gain import allowed


SPECS = {  # forecast constraints, revision radius, all severities, variable coverage
    "P41": ("two",.025,True,True),
    "P41_open": ("open",.025,True,True),
    "P41_up": ("up",.025,True,True),
    "P41_zero": ("two",0.,True,True),
    "P41_wide": ("two",.05,True,True),
    "P41_end": ("two",.025,False,True),
    "P41_row": ("two",.025,True,False),
    "P41_split": ("two",.025,True,True),
}


class Envelope:
    def __init__(self,x,law,mode="two"):
        x = np.asarray(x,float)
        if (x.ndim!=2 or not x.size or len(x)!=len(law.order)
                or not np.isfinite(x).all()):
            raise ValueError("Invalid forecast bank")
        self.r = x[:,0].copy()
        self.law = law
        self.moves = allowed(x,law.t,mode)-self.r[:,None]

    def evaluate(self,p):
        p = np.asarray(p,dtype=float)
        if p.shape!=(self.moves.shape[1],) or not np.isfinite(p).all():
            raise ValueError("Invalid vector of predictions")
        z = self.r+np.einsum("ij,j->i",self.moves,p)
        result = self.law.evaluate(z,self.r)
        return z,result

    def support(self,p):
        z,worst = self.evaluate(p)
        signed = np.sign(z-worst.labels)*worst.weights
        slope = -np.einsum("ji,ik->jk",signed,self.moves)
        gains = -worst.value
        return gains,slope+(gains-slope@p)[:,None]


def fit(x,t,y,w,sizes,event,name):
    mode,radius,allcuts,variable = SPECS[name]
    n = sizes if variable else np.ones_like(y)
    law = Revision(y,event,w,n,t,radius,allcuts)
    problem = Envelope(x,law,mode)
    powers = (1/3,)*3 if allcuts else (.25,.5,.25)
    plan = optimize(problem,powers)
    summary = plan.summary()
    summary["severity_gain"] = summary.pop("stop_gain")
    cut = np.nan
    if law.prior>0.:
        _,check = problem.evaluate(plan.weights)
        np.testing.assert_allclose(-check.value,plan.gains,atol=2.e-10,rtol=0.)
        if np.any(check.value>1.e-9):
            raise ArithmeticError("Returned a negative gain")
        cut = check.cutoff[2] if allcuts else np.nan
    return plan.weights,dict(**summary,method=name,mode=mode,rows=len(y),prior=law.prior,
            events=len(law.y),radius=radius,allcuts=allcuts,variable=variable,
            cutoff=cut,high=int((np.asarray(y)>=t).sum()))
