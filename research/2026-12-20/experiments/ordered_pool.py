"""Choose one Pareto action, audit all prices, and retain a portable ordering rule."""
from dataclasses import dataclass

import numpy as np

from experiments.landmark import emphasis
from experiments.lattice import Point,SCALE,select
from experiments.price_core import Market, bracket
from experiments.price_frontier import enrich,endpoints,project_menu,score_at,target
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor


def sources(first,raw,r,t,mode,alert):
    if first.ndim!=2 or raw.ndim!=2 or first.shape[0]!=raw.shape[0] or r.shape!=(len(raw),):
        raise ValueError("Unaligned inputs")
    values = np.column_stack((r,first,raw))
    if not np.isfinite(values).all() or mode not in ("open","up","two"):
        raise ValueError("Check policy inputs or protection mode")
    if mode!="open":
        bottom = r if mode=="up" else floor(r,t,alert)
        values = values.clip(bottom[:,None],ceiling(r,t,alert)[:,None])
    return values


def choose(cost,ref,mean=False):
    """The model returns an average of at most two complete decisions."""
    def point(v,index):
        return Point(*(int(round(float(a)*SCALE)) for a in v),index)
    pts = [point(v,j) for j,v in enumerate(cost.T)]
    plan = (emphasis if mean else select)(pts,point(ref,-1))
    return plan.first.rule,plan.second.rule,float(plan.rate)


def readout(x,ref,rule):
    i,j,s = rule
    a,b = (x[:,k] if k>=0 else ref for k in (i,j))
    return a+(b-a)*s


def crossing(x):
    return (np.diff(x,axis=1)<-1.e-10).any(axis=1)


def compare(ordered,free,fixed,prices):
    same = endpoints(ordered-free,prices)
    p = np.column_stack((prices[:-1],prices[1:]))
    loss = (1.-p)*ordered[0,:,None]+p*ordered[1,:,None]
    best = score_at(fixed,p.ravel()).min(1).reshape(p.shape)
    return dict(max_excess=float(same.max()),min_excess=float(same.min()),
        integrated=float(np.sum(np.diff(prices)*same.mean(1))),
        max_expert_regret=float((loss-best).max()),
        mean_price=float(same[0,0]),high_price=float(same[-1,1]))


def alternatives(x,env,t,solution,uniform,all_controls):
    active = env.values(x)
    out = dict(experts=x,raw=active,ordered=solution.predict(active,t))
    if all_controls:
        ones = np.ones(active.shape[1])
        out.update(uniform=uniform.predict(active,t),sort=np.sort(active,axis=1),
                   pava=bracket(active,t,ones,ones))
    return out


@dataclass
class Policy:
    name: str
    cutoff: float
    mode: str
    prior: float
    envelope: object
    solution: object
    uniform: object
    rules: dict
    alert: bool

    def predict(self,a,raw,r,inspection=False):
        x = sources(a,raw,r,self.cutoff,self.mode,self.alert)
        maps = alternatives(x,self.envelope,self.cutoff,self.solution,self.uniform,self.mode=="open")
        out = {}
        for name,(source,rule) in self.rules.items():
            z = readout(maps[source],r,rule)
            if self.mode!="open":
                lo = r if self.mode=="up" else floor(r,self.cutoff,self.alert)
                hi = ceiling(r,self.cutoff,self.alert)
                if ((z<lo-1.e-9)|(z>hi+1.e-9)).any():
                    raise ArithmeticError("Invalid bounded policy")
                z = z.clip(lo,hi)
            out[name] = z
        return (out,maps) if inspection else out

    def audit(self,maps,y):
        evidence = Audit(self)
        evidence.add(maps,y)
        yield from evidence.results()


class Audit:
    """Held-out endpoint sums. Keep the price weights fixed at training prevalence."""
    def __init__(self,policy):
        self.policy = policy
        self.costs,self.cross = {},{}
        self.n = self.high = 0

    def add(self,maps,y):
        y = np.asarray(y,float)
        high = y>=self.policy.cutoff
        if (y.ndim!=1 or not len(y) or not np.isfinite(y).all() or
                (self.costs and set(maps)!=set(self.costs))):
            raise ValueError("Invalid held-out labels")
        self.n += len(y)
        self.high += int(high.sum())
        ref = maps["experts"][:,0]
        for name,pred in maps.items():
            if len(pred)!=len(y) or not np.isfinite(pred).all():
                raise ValueError("Invalid held-out forecasts")
            delta = abs(pred-y[:,None])-abs(ref-y)[:,None]
            term = np.stack((delta.sum(0),delta[high].sum(0)/self.policy.prior))
            self.costs[name] = self.costs.get(name,0.)+term
            self.cross[name] = self.cross.get(name,0)+int(crossing(pred).sum())

    def results(self):
        if not self.n:
            raise ValueError("No held-out labels")
        costs = {k:v/self.n for k,v in self.costs.items()}
        for key in costs:
            if key=="experts":
                continue
            yield dict(policy=key,n=self.n,high_records=self.high,
                high_mass_ratio=self.high/(self.n*self.policy.prior),crossings=self.cross[key],
                **compare(costs[key],costs["raw"],costs["experts"],self.policy.envelope.edge))


def train(a,raw,r,t,w,y,h,mode="open",alert=True,budget=40,maxiter=48):
    name = "P24" if mode=="open" else "P24_"+mode
    x = sources(a,raw,r,t,mode,alert)
    m = Market(h,t,y,w)
    env = enrich(m,x,budget,maxiter)
    solution,uniform,checks = project_menu(m,env.values(x),env)
    maps = alternatives(x,env,t,solution,uniform,mode=="open")
    cost = {k:m.costs(v) for k,v in maps.items()}
    base = cost["experts"][:,0]
    rules,comparisons = {},[]
    for k,values in maps.items():
        tag = name if k=="ordered" else name+"_"+k
        rules[tag] = k,choose(cost[k],base)
        if k=="ordered":
            rules[tag+"_mean"] = k,choose(cost[k],base,True)
        if k!="experts":
            comparisons.append(dict(method=tag,policy=k,n=len(r),
                   crossings=int(crossing(values).sum()),
                   **compare(cost[k],cost["raw"],cost["experts"],env.edge)))
    # On each active interval the difference from the convex comparator is
    # convex in price. Use the actual *endpoint* feasibility residuals.
    gap = env.price_error()
    dz = endpoints(cost["ordered"]-env.risk,env.edge)
    bounds = np.column_stack((gap[:-1],gap[1:]))+dz
    limit = np.column_stack((target(env.edge[:-1]),target(env.edge[1:])))
    report = dict(mode=mode,queries=env.queries,calls=env.calls,iteration_limits=env.limited,
          prior=m.prior,vertices=len(env.weights),max_gap=gap.max(),mean_gap=gap[0],
          high_gap=gap[-1],ratio=np.max(gap/target(env.edge)),max_bound=bounds.max(),
          mean_bound=bounds[0,0],high_bound=bounds[-1,1],
          bound_ratio=np.max(bounds/limit),**checks)
    policy = Policy(name,t,mode,m.prior,env,solution,uniform,rules,alert)
    return policy,report,comparisons
