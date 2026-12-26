"""Retrospective block-law information bounds on the two frozen directions."""
from __future__ import annotations

from fractions import Fraction
from math import fsum, log
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from experiments import decision_diagnostics as source
from experiments.direction_segments import BASELINES, CANDIDATES, DEST, TREE, slopes


POWER, LEVEL = .80, .05
KL_REQUIRED = POWER*log(POWER/LEVEL)+(1.-POWER)*log((1.-POWER)/(1.-LEVEL))


def centered_log(u):
    """log(1-u)+u/(1-u). A series prevents cancellation near zero."""
    out = np.empty_like(u)
    small = np.abs(u) < .001
    t = u[small]
    out[small] = t*t*(.5 + t*(2/3 + t*(.75 + t*(.8 + t*(5/6)))))
    v = u[~small]
    out[~small] = np.log1p(-v) + v/(1-v)
    return out


def reverse_kl(values, *, total=None):
    """Minimize KL(uniform || q) on the support with dot(q, values) >= 0."""
    x = np.asarray(values, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not x.size
            or x.max() <= 0.):
        raise ValueError("Need finite block sums including harms")
    total = fsum(x) if total is None else total
    if not total < 0.:
        raise ValueError("Need a strictly beneficial sum")
    z = x/x.max()
    if not np.isfinite(z).all():
        raise ArithmeticError("Condition number too large")
    # Maximize mean log(1-theta*z). Work on entries that affect the equation.
    active = z[z != 0.]
    signal = total/x.max()
    largest = float(np.abs(active).max())
    def equation(theta):
        v = theta*active
        if theta*largest < .5:
            # Preserve the compensated intercept, even if 1-v rounds to one.
            return signal + fsum(active*(v/(1.-v)))
        return fsum(active/(1.-v))
    if equation(0.) >= 0.:
        raise ArithmeticError("Unresolved sign after rescaling")
    theta = brentq(equation, 0., np.nextafter(1.,0.), xtol=1.e-280,
                   rtol=1.e-15, maxiter=500)
    u = z*theta
    ratio = 1./(1.-u)
    kl = fsum(centered_log(u))/len(u)
    direct = fsum(np.log1p(-u))/len(u)
    mass_gap = abs(fsum(ratio)/len(ratio)-1.)
    mean_gap = abs(fsum(ratio*z))/fsum(np.abs(ratio*z))
    # The dual and primal must agree, including on very unbalanced populations.
    if (not 0. < kl < np.inf or mass_gap > 5.e-10 or mean_gap > 5.e-10
            or abs(direct-kl) > max(1.e-12, kl*5.e-9)):
        raise ArithmeticError("KL root did not satisfy primal or dual check")
    return float(kl), ratio, max(mass_gap,mean_gap), abs(direct-kl)


def bound(values, strict, *, total=None):
    """A fixed-point requirement or the corresponding derivative condition."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite block sums")
    positive = fsum(x[x > 0.])
    negative = -fsum(x[x < 0.])
    total = fsum(x) if total is None else total
    result = dict(blocks=len(x), harmful=int((x>0.).sum()), helpful=int((x<0.).sum()),
                  ratio=negative/positive if positive else (np.inf if negative else None),
                  status="failed", kl=None, draws=None, multiple=None,
                  primal_gap=None, dual_gap=None)
    if total > 0. or (strict and total == 0.):
        return result
    if positive == 0.:
        return dict(result, status="one_sided")
    if total == 0.:
        return dict(result, status="weak_boundary", kl=0., draws=np.inf, multiple=np.inf)
    kl, _, residual, gap = reverse_kl(x,total=total)
    draws = KL_REQUIRED/kl
    return dict(result, status="interior", kl=kl, draws=draws,
                multiple=draws/len(x), primal_gap=residual, dual_gap=gap)


def excess(y, b, a, ref, denominator):
    """Absolute loss for b+(a-b)/denominator minus that for ref.

    Use a difference of predictions when both are on the same side.
    Resolve a nearly tied row from the exact binary inputs when needed.
    """
    if denominator not in (1,20):
        raise ValueError("Only the prespecified steps are supported")
    step = (a-b)/denominator
    residual = (b-y)+step
    other = ref-y
    side = np.where(residual<0.,-1.,1.)
    same = np.signbit(residual) == np.signbit(other)
    out = side*np.where(same, (b-ref)+step, residual+other)
    identical = (a==ref) & ((denominator==1) | (b==ref))
    out[identical] = 0.
    scale = np.abs(a)+np.abs(b)+np.abs(y)+np.abs(ref)
    tol = np.finfo(float).eps*16.*scale
    for i in np.flatnonzero(~identical & ((np.abs(out)<=tol) | (np.abs(residual)<=tol))):
        u,v,w,z = (Fraction(float(x[i])) for x in (b,a,y,ref))
        out[i] = float(abs(u+(v-u)/denominator-w)-abs(z-w))
    return out


def checked_sum(values, exact=None, scale=None):
    """Resolve near cancellation against exact raw inputs if provided."""
    values = np.asarray(values, dtype=float)
    total = fsum(values)
    if not np.isfinite(total):
        raise ArithmeticError("Invalid aggregate")
    mass = float(np.abs(values).sum())
    error_scale = mass if scale is None else max(mass,float(scale))
    if mass and abs(total) <= np.finfo(float).eps*64.*error_scale:
        if exact is not None:
            return float(exact())
        return float(sum((Fraction(float(z)) for z in values), Fraction()))
    return total


def grouped(values, order, offsets, exact=None):
    """Sum by group with compensation, resolving tiny residuals before testing."""
    ordered = values[order]
    totals = np.empty(len(offsets)-1,dtype=float)
    for k,(i,j) in enumerate(zip(offsets,offsets[1:])):
        if j-i == 1:
            totals[k] = ordered[i]
            continue
        block = ordered[i:j]
        totals[k] = checked_sum(block, None if exact is None else lambda: exact(order[i:j]))
    return totals


def exact_total(rows, y, b, a, ref, high, label, rare):
    """Exact arithmetic on the supplied binary inputs for a cancellation."""
    answer = Fraction()
    for i in rows:
        if rare and not high[i]:
            continue
        x,z,w,v = (Fraction(float(q[i])) for q in (b,a,y,ref))
        if label == "slope":
            answer += (z-x if x>w else x-z if x<w else abs(z-x))
        else:
            answer += abs(x+(z-x)/(20 if label=="step" else 1)-w)-abs(v-w)
    return answer


def compute_case(identity, y, g, cutoff, p, row):
    b, a = p[TREE], p[identity["method"]]
    high = y >= cutoff
    n = len(y)
    ix = np.unique(g, return_inverse=True)[1]
    counts = np.bincount(ix)
    order = np.argsort(ix,kind="stable")
    offsets = np.r_[0,counts.cumsum()]
    mass = np.bincount(ix[high], minlength=len(counts))
    active = int((mass>0).sum())
    if (n, int(high.sum()), len(counts), active) != tuple(row[k] for k in
                                                        ("n","high","blocks","high_blocks")):
        raise ValueError("Block identities changed")
    prior = np.abs(b-y)
    s = 1/20
    delta = excess(y,b,a,b,20)
    vals = {"slope":slopes(y,b,a-b), "step":delta, "delta":excess(y,b,a,b,1)}
    info = []
    brief = dict(identity,step=s)
    for label, gap in vals.items():
        for rare in (False,True):
            den = mass if rare else counts
            part = gap*high if rare else gap
            suffix = "_high" if rare else ""
            def exact(rows):
                return exact_total(rows,y,b,a,b,high,label,rare)
            blocks = grouped(part,order,offsets,exact)
            total = checked_sum(part,lambda:exact(range(n)))
            loss = total/den.sum()
            rest = total-blocks
            uncertain = (np.abs(rest)<=np.finfo(float).eps*128.*np.abs(part).sum())
            for k in np.flatnonzero(uncertain & (blocks!=0.)):
                rest[k] = float(exact(np.flatnonzero(ix!=k)))
            omitted = float(np.max(rest/(den.sum()-den)))
            if label == "step":
                ref = prior[high] if rare else prior
                brief["delta"+suffix] = loss
                brief["pct"+suffix] = loss/ref.mean()*100
                brief["leave"+suffix] = omitted
            else:
                np.testing.assert_allclose(loss,row[label+suffix],rtol=1.e-11,atol=2.e-12)
                if label == "slope":
                    np.testing.assert_allclose(omitted,row["worst_slope"+suffix],
                                               rtol=1.e-11,atol=2.e-12)
            res = bound(blocks,strict=rare,total=total)
            if (res["status"] == "failed") != (loss>0 or (rare and loss==0)):
                raise ArithmeticError("Mean sign changed under block aggregation")
            num = res["draws"]
            equivalent = num*active/len(counts) if rare and num is not None else None
            info.append(dict(identity,comparison=label,metric="high" if rare else "overall",
                             per_record=loss,active_high=active,active_draws=equivalent,**res))
    brief["paired"] = brief["delta"]<=0. and brief["delta_high"]<0.
    brief["robust"] = brief["paired"] and brief["leave"]<=0. and brief["leave_high"]<0.
    brief["joint"] = brief["paired"]
    for ref in BASELINES[1:]:
        paired = excess(y,b,a,p[ref],20)
        def precise(rare):
            return exact_total(range(n),y,b,a,p[ref],high,"step",rare)
        # Unlike the tree comparison the reference can almost cancel the step.
        # Account for rounding in both the step and the reference subtraction.
        scale = np.abs(a)+np.abs(b)+np.abs(y)+np.abs(p[ref])
        ok = (checked_sum(paired,lambda:precise(False),scale.sum())<=0.
              and checked_sum(paired[high],lambda:precise(True),scale[high].sum())<0.)
        brief["joint"] = brief["joint"] and ok
    return brief, info


def run():
    source.dv.check_seals()
    keys = ["stage","task","seconds","method"]
    rows = pd.read_csv(DEST/"segments.csv",float_precision="round_trip").set_index(
        keys, verify_integrity=True)
    demo, restrictions = [], []
    for stage,tasks in source.TASKS.items():
        for task in tasks:
            for sec,y,g,cutoff,p,_ in source.load(stage,task):
                for method in CANDIDATES:
                    key = (stage,task,sec,method)
                    example, details = compute_case(dict(zip(keys,key)),y,g,cutoff,p,rows.loc[key])
                    demo.append(example)
                    restrictions.extend(details)
            print(stage,task,"checked",flush=True)
    estimated, table = pd.DataFrame(demo), pd.DataFrame(restrictions)
    counts = [len(rows),len(demo),len(table)]
    if (counts != [58,58,348] or table.duplicated(keys+["metric","comparison"]).any()
            or not rows.index.sort_values().equals(estimated.set_index(keys).index.sort_values())):
        raise ArithmeticError("Expected exactly two paths per cell and six comparisons each")
    for name, frame in (("five_percent_step",estimated),("information",table)):
        frame.to_csv(DEST/(name+".csv"),index=False,float_format="%.17g")
    print("Binary divergence required", KL_REQUIRED)
    print("Largest primal and dual residuals",table[["primal_gap","dual_gap"]].max().to_dict())
    print(estimated.groupby(["stage","method"])[["paired","robust","joint"]].sum().to_string())
    print(table.groupby(["comparison","status"]).size().to_string())


if __name__ == "__main__":
    run()
