"""P160–161. Compare estimates of fixed actions using assignments of actual labels."""
import numpy as np

from experiments.assignment import lookup, path, schedule, energy
from experiments.assignment_transport import balance, integrate
from experiments.menu_sampling import representatives

RULES = ("main","initial","two","eight","long","flat","root","adjusted","transport","insert")


def gain(y,w,q,t):
    loss = abs(q-y[:,None])
    value = loss[:,[0]]-loss
    return np.stack([np.average(a,axis=0,weights=w) for a in (value,value*(y>=t)[:,None])])


def one(y,w,q,t,f,cells,active,seed,full=True):
    """One independent-record draw. Report dispersion within each path only."""
    n = len(y)
    length = 256 if full else 64
    order,u = schedule(n,seed,length)
    states,count = path(y,cells,w,q,f,t,active,order,u)
    actual = gain(y,w,q,t)
    np.testing.assert_allclose(actual,states[0,:2],rtol=1.e-11,atol=1.e-11)
    answer = dict(main=states[:64,:2].mean(0),initial=actual,
                  insert=states[:64,:2].mean(0))
    answer["insert"][1] = states[:64,2].mean(0)
    ref,pair = energy(states[:64,:2])
    diag = dict(groups=n,high_groups=int(sum(y>=t)),states=64,
                swaps=count[1:64,0].sum(),changed_labels=count[1:64,1].sum(),
                changed_high=count[1:64,2].sum(),insert_mass=count[:64,3].mean(),
                all_disp=ref[0],high_disp=ref[1],all_pairs=pair[0],high_pairs=pair[1],
                weighted_high_lo=count[:64,5].min(),weighted_high_hi=count[:64,5].max())
    if full:
        for name,steps in (("two",2),("eight",8),("long",256)):
            answer[name] = states[:steps,:2].mean(0)
        for name,prob in (("flat",np.ones_like(f)),("root",np.sqrt(f))):
            other,_ = path(y,cells,w,q,prob,t,active,order[:63],u[:63])
            answer[name] = other[:,:2].mean(0)
        plan = balance(f,cells)
        answer["transport"] = integrate(plan,y,w,q,t)
        diag.update(iterations=plan.iterations,margin_error=plan.error)
    return answer,diag


def tables(law,actions,y,t,groups,weight,representative_seed,seed,full=True,allow_insert=None):
    """Estimate gain tables. Use insertion only in an entirely high-absent panel."""
    q,y,g,w = [np.asarray(v) for v in (actions,y,groups,weight)]
    n = len(y)
    if (not n or y.shape!=(n,) or law.n!=n or not np.isfinite(t) or not np.isfinite(y).all()
            or q.ndim!=2 or q.shape[0]!=n or q.shape[1]<2 or not np.isfinite(q).all()
            or g.shape!=(n,) or w.shape!=(n,) or not np.isfinite(w).all() or (w<=0.).any()):
        raise ValueError("Unaligned forecast gains")
    if allow_insert is None:
        allow_insert = not np.any(y>=t)
    if allow_insert and np.any(y>=t):
        raise ValueError("Insertion would replace measured high labels")
    prob = law.p+.001/law.k
    cells = lookup(y,law.lower,law.width,law.k)
    active = int(lookup(t,law.lower,law.width,law.k).item())
    direct = gain(y,w,q,t)
    estimates, diagnostics = {},[]
    for draw,(idx,weights,_) in enumerate(representatives(g,w,representative_seed)):
        values,info = one(y[idx],weights,q[idx],t,prob[idx],cells[idx],active,
                          [*seed,draw],full)
        if len(idx)<2:
            # P152 uses the actual weighted table for an unsupported block.
            values = {key:direct for key in values}
            for key in ("all_disp","high_disp","all_pairs","high_pairs"):
                info[key] = 0.
        for key,item in values.items():
            estimates[key] = estimates.get(key,0.)+item
        diagnostics.append(dict(draw=draw,records=n,singletons=len(idx)==n,
                                absent=bool(allow_insert),**info))
    scores = {key:value/len(diagnostics) for key,value in estimates.items()}
    if not allow_insert:
        scores["insert"] = scores["main"].copy()
    if full:
        scores["adjusted"] = direct + (scores["main"]-scores["initial"])
        if set(scores)!=set(RULES):
            raise ArithmeticError("Missing estimator")
    if len(diagnostics)==1:
        np.testing.assert_allclose(scores["initial"],direct,rtol=1.e-10,atol=1.e-11)
    if not np.isfinite(list(scores.values())).all():
        raise ArithmeticError("Invalid score")
    return scores,diagnostics
