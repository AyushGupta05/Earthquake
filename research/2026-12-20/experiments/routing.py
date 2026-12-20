"""P30. Compile a pre-query tree into one family and one act per occupied leaf."""
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from experiments.directional import NAMES
from experiments.geometry_fit import stable
from experiments.landmark import inner,grid
from experiments.lattice_rule import RATIOS
from experiments.one_choice import solve,rounded
from experiments.price_core import Market
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.replay import median
from experiments.screen import HEADS


WIDTH = 1+2*len(RATIOS)
PRICES = len(RATIOS)


def query(z,st,u,baseline=False):
    if (u.shape!=(len(z),len(NAMES)) or not np.isfinite(u).all()
            or st.ndim!=2 or len(st)!=len(z) or not np.isfinite(st).all()
            or not np.isfinite(z).all()):
        raise ValueError("Check pre-query features")
    return np.column_stack((st,z)) if baseline else np.column_stack((st,z,stable(u)))


@dataclass
class Partition:
    tree: object
    labels: np.ndarray
    restricted: bool = False

    def group(self,z,st,u):
        if self.tree is None:
            return np.zeros(len(z),int)
        raw = self.tree.apply(query(z,st,u,self.restricted))
        ids = np.searchsorted(self.labels,raw)
        if ids.max()>=len(self.labels) or not np.array_equal(self.labels[ids],raw):
            raise ArithmeticError("Unoccupied tree leaf")
        return ids


def partition(z,st,u,y,w,k,restricted=False):
    if k==1:
        return Partition(None,np.array([0]))
    features = query(z,st,u,restricted)
    mu = np.average(y,axis=0,weights=w)
    sd = np.sqrt(np.average((y-mu)**2,axis=0,weights=w))
    tree = DecisionTreeRegressor(max_leaf_nodes=k,max_depth=10,min_samples_leaf=160,random_state=2751)
    tree.fit(features,(y-mu)/np.maximum(.01,sd),sample_weight=w/w.mean())
    return Partition(tree,np.unique(tree.apply(features)),restricted)


def columns(f,r,t,probe,z,st):
    x = design(f,r,t,z,st)
    g,_ = probe.predict(f,x)
    return np.column_stack((r,grid(f,t),grid(g,t)))


@dataclass
class Gate:
    partition: Partition
    choices: np.ndarray

    def prequery(self,z,st,u):
        take = self.partition.group(z,st,u)
        selected = self.choices[take]
        if selected.min()<0 or selected.max()>=len(HEADS)*WIDTH:
            raise ValueError("Invalid routing table")
        return selected//WIDTH,selected%WIDTH


@dataclass
class Program:
    cutoff: float
    probes: dict
    policies: dict
    costs: np.ndarray

    def predict(self,name,z,st,u,access):
        """The selected head is the only function evaluated on each row."""
        head,choice = self.policies[name].prequery(z,st,u)
        result = np.full(len(z),np.nan)
        for i,key in enumerate(HEADS):
            ix = np.flatnonzero(head==i)
            if not len(ix):
                continue
            p = access(key,ix)
            f = UniformBins(p)
            values = columns(f,median(p).astype(float),self.cutoff,self.probes[key],z[ix],st[ix])
            result[ix] = values[np.arange(len(ix)),choice[ix]]
        if not np.isfinite(result).all():
            raise ArithmeticError("Missing predictions")
        return result,head


def contributions(x,h,t,y,w,groups,obs):
    """Use one common high-label denominator across every cell of the partition."""
    if (x.ndim!=2 or len(x)!=len(y) or h.n!=len(x) or np.shape(w)!=(len(x),)
            or (w<=0.).any() or not np.isfinite(w).all() or not np.isfinite(x).all()
            or not np.array_equal(np.unique(groups),np.arange(groups.max()+1))):
        raise ValueError("Check routing calibration")
    table = []
    for g in range(groups.max()+1):
        take = groups==g
        f = UniformBins(h.p[take],h.lower,h.width)
        a,wg,yg = x[take],w[take],y[take]
        high = (obs>0. and (yg>=t).any()) or (obs<1. and (f.prob(t)<1.).any())
        if high:
            law = Market(f,t,yg,wg,obs)
            cost = law.costs(a)
            cost[1] *= law.prior
        else:
            def err(z):
                return (obs*np.abs(z-yg)+(1.-obs)*(2.*f.integral(z)-z))
            mean = np.array([np.average(err(z),weights=wg) for z in a.T])
            cost = np.stack((mean,np.zeros_like(mean)))
        table.append(wg.sum()/w.sum()*(cost-cost[:,[0]]).T)
    return np.stack(table)


def restricted(cost,cols):
    solution = solve(rounded(cost[:,cols]))
    return cols[solution.options],solution.summary()


def single_family(cost):
    best,chosen,reports = 0,np.zeros(len(cost),int),[]
    for k in range(len(HEADS)):
        indices = k*WIDTH+np.arange(WIDTH)
        fit = solve(rounded(cost[:,indices]),global_fallback=True)
        reports.append(fit)
        if fit.product>best:
            best,chosen = fit.product,indices[fit.options]
    leader = max(reports,key=lambda v:v.product)
    rec = leader.summary()
    # These statistics concern a union of separate fixed-family subproblems.
    rec.update(upper=max(r.summary()["upper"] for r in reports),
           root=max(r.summary()["root"] for r in reports),
           rounded=max(r.summary()["rounded"] for r in reports),
           nodes=sum(v.nodes for v in reports),closed=max(v.upper for v in reports)==best,
           fractional=any(v.root.split for v in reports),
           quadratic=max(r.summary()["quadratic"] for r in reports),
           fraction=np.nan)
    return chosen,rec


def lock_family(programs):
    """Same network family for an entire fold. Average costs over deadlines."""
    if not programs or len({p.cutoff for p in programs})!=1:
        raise ValueError("Joint family selection needs one fold with a common cutoff")
    tables = [p.costs for p in programs]
    table = np.vstack(tables)/len(tables)
    choices,report = single_family(table)
    gains = -table[np.arange(len(table)),choices].sum(0)
    abstain = bool(min(gains)<0.)
    if abstain:
        choices = np.zeros(len(choices),int)
    if len(np.unique(choices//WIDTH))!=1:
        raise ArithmeticError("A fixed family must be constant across deadlines")
    notes = []
    start = 0
    for p,t in zip(programs,tables):
        pick = choices[start:start+len(t)]
        start += len(t)
        p.policies["P30_family"] = Gate(p.policies["P30"].partition,pick)
        local = -t[np.arange(len(t)),pick].sum(0)
        notes.append(dict(method="P30_family",groups=len(t),distinct=1,
                         mean_gain=local[0],high_mass=local[1],reverted=abstain,
                         fold_mean=gains[0],fold_high=gains[1],scope="fold",**report))
    return notes


def train(heads,t,z,st,u,y,w,seq):
    if set(heads)!=set(HEADS):
        raise ValueError("Provide all training heads")
    views = {k:UniformBins(heads[k]) for k in HEADS}
    ref = median(heads["mix"]).astype(float)
    pool = UniformBins(np.mean([heads[k] for k in HEADS],axis=0,dtype=float))
    response = [ref,pool.quantile(.9)-pool.quantile(.1),np.sqrt((1.-pool.prob(t)).clip(0.,1.))]
    probes,blocks = {},[]
    j = int(np.flatnonzero(RATIOS==4.)[0])
    for name in HEADS:
        r = median(heads[name]).astype(float)
        f = views[name]
        v = grid(f,t)
        response.extend((r-ref,v[:,j]-r))
        x = design(f,r,t,z,st)
        probes[name],_,corr = inner(f,r,t,x,y,w,seq)
        blocks.append(np.column_stack((r,v,grid(corr,t))))
    actions = np.column_stack(blocks)
    np.testing.assert_array_equal(actions[:,0],ref)
    allcols = np.arange(actions.shape[1])
    outputs,notes = {},[]
    for name,k,old in (("P30",24,False),("P30_constant",1,False),
                       ("P30_fine",64,False),("P30_no_direction",24,True)):
        part = partition(z,st,u,np.column_stack(response),w,k,old)
        g = part.group(z,st,u)
        cost = contributions(actions,pool,t,y,w,g,.5)
        def add(key,pair,table=cost):
            choices,note = pair
            gains = -table[np.arange(len(choices)),choices].sum(0)
            # Check the realized unrounded calibration gains as well.
            if min(gains)<0.:
                choices = np.zeros(len(choices),int)
                abstain = True
            else:
                abstain = False
            outputs[key] = Gate(part,choices)
            notes.append(dict(method=key,scope="deadline",groups=len(choices),distinct=len(np.unique(choices//WIDTH)),
                              mean_gain=gains[0],high_mass=gains[1],reverted=abstain,**note))
        add(name,restricted(cost,allcols))
        if name=="P30":
            add("P30_mix",restricted(cost,allcols[:WIDTH]))
            add("P30_raw",restricted(cost,allcols[allcols%WIDTH<=PRICES]))
            primary_cost = cost
            add("P30_family_time",single_family(cost))
            model = contributions(actions,pool,t,y,w,g,0.)
            add("P30_model",restricted(model,allcols),model)
    return Program(t,probes,outputs,primary_cost),notes
