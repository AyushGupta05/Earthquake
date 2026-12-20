"""Fit one projected vector of cost-sensitive forecasts from a single posterior."""
from dataclasses import dataclass

import numpy as np
from sklearn.tree import ExtraTreeRegressor

from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import choose,readout
from experiments.price_core import Market,bracket
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.student_core import Objective
from experiments.surplus_rule import floor


PRICES = np.array([1.,2.,4.,8.,16.,32.,64.])
STEPS = 48
NAMES = ("P25","P25_hard","P25_future","P25_raw","P25_pool")


def initial(f,t):
    return np.maximum.accumulate(wmed(f,t,PRICES),axis=1)


@dataclass
class Update:
    tree: object
    shift: np.ndarray

    def apply(self,z,x,lo,hi):
        return (z+self.shift[self.tree.apply(x)]).clip(lo,hi)


@dataclass
class Student:
    cutoff: float
    bounds: tuple
    low: np.ndarray
    updates: list
    ordered: bool

    def forecast(self,f,x):
        z = initial(f,self.cutoff)
        for v in self.updates:
            z = v.apply(z,x,*self.bounds)
            if self.ordered:
                z = self.project(z)
        return z

    def project(self,x):
        return bracket(x,self.cutoff,self.low,self.low*PRICES)


def fit(f,x,t,y,w,teacher,observed=.5,ordered=True,steps=STEPS):
    if (f.n!=teacher.n or f.n!=len(x) or f.k!=teacher.k or
            (f.width,f.lower)!=(teacher.width,teacher.lower)
            or x.ndim!=2 or steps<=0 or not np.isfinite(x).all()):
        raise ValueError("Check the student, teacher and feature alignment")
    objective = Objective(teacher,t,y,w,PRICES,observed)
    result = Student(t,(objective.lower,objective.upper),objective.importance,[],ordered)
    z = initial(f,t)
    score = objective.loss(z)
    log = dict(start=score,raw_cost=0.,order_cost=0.,skipped=0,cross=0,rows=f.n*steps)
    for k in range(steps):
        target = -objective.gradient(z)/objective.scale
        split = ExtraTreeRegressor(max_leaf_nodes=24,max_depth=9,min_samples_leaf=30,
                                   max_features=.8,random_state=9721+k)
        split.fit(x,target,sample_weight=objective.w*f.n)
        shift = objective.shifts(z,split.apply(x),split.tree_.node_count)
        update = Update(split,.2*shift)
        tentative = update.apply(z,x,*result.bounds)
        raw = objective.loss(tentative)
        if raw>score+1.e-9:
            raise ArithmeticError("Leaf fit increased the objective")
        log["cross"] += int((np.diff(tentative,axis=1)<-1.e-10).any(1).sum())
        next_z = result.project(tentative) if ordered else tentative
        post = objective.loss(next_z) if ordered else raw
        if post>raw+1.e-9:
            raise ArithmeticError("Ordering increased the objective")
        if post>score:
            log["skipped"] += 1
            continue
        log["raw_cost"] += raw-score
        log["order_cost"] += post-raw
        z,score = next_z,post
        result.updates.append(update)
    np.testing.assert_allclose(z,result.forecast(f,x),rtol=1.e-12,atol=1.e-12)
    return result,dict(**log,end=score,stages=len(result.updates))


def candidates(menu,r,t,mode,alert):
    """Offer three fractions of each proposed move from the reference."""
    if mode not in ("up","two","open"):
        raise ValueError("Unknown mode")
    a = np.column_stack([r[:,None]+step*(menu-r[:,None]) for step in (.25,.5,1.)])
    if mode!="open":
        lo = r if mode=="up" else floor(r,t,alert)
        a = a.clip(lo[:,None],ceiling(r,t,alert)[:,None])
    return a


@dataclass
class Package:
    models: dict
    rules: dict
    cutoff: float
    alert: bool

    def predict(self,f,r,x,pool=None,pool_x=None,menus=False,include_pool=True):
        """P25 with its matched controls needs only f, r and x at deployment."""
        if include_pool and ("P25_pool" in self.models) and (pool is None or pool_x is None):
            raise ValueError("The pooled control needs the 15-model distribution")
        values = {"P25_tilt":initial(f,self.cutoff)}
        for name,model in self.models.items():
            if name=="P25_future" and model is self.models["P25"]:
                values[name] = values["P25"]
                continue
            if name=="P25_pool":
                if not include_pool:
                    continue
                values[name] = model.forecast(pool,pool_x)
            else:
                values[name] = model.forecast(f,x)
        if "P25_raw" in values:
            values["P25_end"] = self.models["P25_raw"].project(values["P25_raw"])
        out = {"P25_fixed1":values["P25"][:,0],"P25_fixed4":values["P25"][:,2]}
        for name,(source,mode,rule) in self.rules.items():
            if source=="P25_pool" and not include_pool:
                continue
            choices = candidates(values[source],r,self.cutoff,mode,self.alert)
            a = readout(choices,r,rule)
            if mode!="open":
                left = r if mode=="up" else floor(r,self.cutoff,self.alert)
                a = a.clip(left,ceiling(r,self.cutoff,self.alert))
            out[name] = a
        return (out,values) if menus else out


def learn(f,r,t,x,pool,pool_x,y,w,group,future=None,alert=True,steps=STEPS,keys=NAMES):
    if "P25" not in keys or not set(keys).issubset(NAMES):
        raise ValueError("Specify P25 and valid ablations")
    r,y,w = map(f.vector,(r,y,w))
    if np.shape(group)!=(f.n,) or pool.n!=f.n or (future is not None and future.n!=f.n):
        raise ValueError("Unaligned training data")
    cal = block_split(group)==0
    idx = ~cal
    all_rows = np.ones(len(idx),bool)
    logs,plans,models = [],{},{}
    def sub(p,i):
        return UniformBins(p.p[i],p.lower,p.width)
    def law(p):
        g = sub(p,cal)
        labels = y[cal]
        if not (labels>=t).any() and not (g.prob(t)<1.).any():
            return None
        return Market(g,t,labels,w[cal])
    free,mentor = law(f),law(pool)
    def calibrate(key,points):
        modes = ("open","two","up") if key in ("P25","P25_pool") else ("open",)
        for mode in modes:
            name = key if mode=="open" else key+"_"+mode
            data = candidates(points,r[cal],t,mode,alert)
            def add(label,m,mean=False):
                if m is None:
                    rule = (-1,-1,0.)
                else:
                    cost = m.costs(np.column_stack((data,r[cal])))
                    rule = choose(cost[:,:-1],cost[:,-1],mean)
                plans[label] = key,mode,rule
            add(name,free)
            if key in ("P25","P25_pool"):
                add(name+"_mean",free,True)
                add(name+"_mentor",mentor)
    calibrate("P25_tilt",initial(sub(f,cal),t))
    for key in (name for name in NAMES if name in keys):
        if key=="P25_future" and future is None:
            # Reuse the primary calculation at 5s, or on a single-view task.
            models[key] = models["P25"]
            plans[key] = (key,"open",plans["P25"][2])
            continue
        source,features = (pool,pool_x) if key=="P25_pool" else (f,x)
        teacher = future if key=="P25_future" else pool
        for phase,i in (("select",idx),("deploy",all_rows)):
            model,rec = fit(sub(source,i),features[i],t,y[i],w[i],sub(teacher,i),
                        1. if key=="P25_hard" else .5,key!="P25_raw",steps)
            logs.append(dict(method=key,phase=phase,**rec))
            if phase=="select":
                pred = model.forecast(sub(source,cal),features[cal])
                calibrate(key,pred)
                if key=="P25_raw":
                    calibrate("P25_end",model.project(pred))
            else:
                models[key] = model
    return Package(models,plans,t,alert),logs
