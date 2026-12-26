"""P36. Apply finite corrections to both endpoints of every supported price interval."""
from dataclasses import dataclass

import numpy as np

from experiments.ordered_pool import Audit,choose,compare,crossing,readout,sources
from experiments.price_core import Market
from experiments.price_frontier import endpoints,enrich,target
from experiments.uncross import uncross


@dataclass
class Plan:
    cutoff: float
    prior: float
    envelope: object
    gates: dict
    rules: dict

    def predict(self,a,raw,r,inspection=False):
        x = sources(a,raw,r,self.cutoff,"open",False)
        inputs = self.envelope.values(x)
        maps = dict(experts=x,raw=inputs)
        for label,gate in self.gates.items():
            maps[label] = gate.predict(inputs)
        out = {k:readout(maps[name],r,rule) for k,(name,rule) in self.rules.items()}
        return (out,maps) if inspection else out

    def audit(self,maps,y):
        evidence = Audit(self)
        evidence.add(maps,y)
        yield from evidence.results()


def train(a,raw,r,t,w,y,h,budget=40,maxiter=48):
    x = sources(a,raw,r,t,"open",False)
    m = Market(h,t,y,w)
    env = enrich(m,x,budget,maxiter)
    inputs = env.values(x)
    candidates = m.costs(x)
    base = candidates[:,0]
    reports,design = [],[]
    gates,rules = {},dict(P36_raw=("raw",choose(env.risk,base)))
    gap = env.price_error()
    limit = target(np.column_stack((env.edge[:-1],env.edge[1:])))
    def add(label,z,cost):
        design.append(dict(policy=label,n=len(r),crossings=int(crossing(z).sum()),
                           **compare(cost,env.risk,candidates,env.edge)))
    add("raw",inputs,env.risk)
    for label,method,simple in (("interpolate","P36",False),("binary","P36_binary",True)):
        z,gates[label],info = uncross(m,inputs,env.edge,simple)
        cost = m.costs(z)
        rules[method] = label,choose(cost,base)
        rules[method+"_mean"] = label,choose(cost,base,True)
        add(label,z,cost)
        error = endpoints(cost-env.risk,env.edge)
        bound = np.column_stack((gap[:-1],gap[1:]))+error
        reports.append(dict(method=method,policy=label,queries=env.queries,calls=env.calls,
                      prior=m.prior,vertices=len(env.weights),max_gap=gap.max(),
                      max_bound=bound.max(),mean_bound=bound[0,0],high_bound=bound[-1,1],
                      bound_ratio=np.max(bound/limit),**info))
    return Plan(t,m.prior,env,gates,rules),reports,design
