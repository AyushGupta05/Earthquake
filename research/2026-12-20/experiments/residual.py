"""Residual-zero control inspired by Kang (see docs/residual-control.md)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.pricing import guarded_cap

PRESSURES = (1., 4., 16.)
RATIOS = (1., 1.05, 1.1, 1.2, 1.4, 1.6, 2., 3., 4., 8., 16., 32., 64., 128., 257.)
STEPS = (0., .25, .5, .75, 1.)
SEED = 3175


def groups(y, t, group):
    distinct, unit = np.unique(group, return_inverse=True)
    if len(distinct)<3:
        raise ValueError("Need at least three units")
    high = np.bincount(unit,weights=(y>=t).astype(float))>0
    rng = np.random.default_rng(SEED)
    order = np.r_[rng.permutation(np.flatnonzero(high)),rng.permutation(np.flatnonzero(~high))]
    folds = np.empty(len(distinct),int)
    folds[order] = np.arange(len(distinct))%3
    return folds[unit]


def tree(x, y, w):
    return HistGradientBoostingRegressor(loss="squared_error",learning_rate=.07,
        max_iter=80, max_leaf_nodes=15, min_samples_leaf=30,l2_regularization=1.,
        early_stopping=False, random_state=SEED).fit(x,y,sample_weight=w/w.mean())


def student(x,y,r,w,t,width,pressure):
    if width<=0 or not np.isfinite(width):
        raise ValueError("Positive margin required")
    if pressure=="ordinary":
        return tree(x,y-r,w)
    ramp = np.clip(1.+(y-t)/width,0.,1.)
    return tree(x,ramp*(y-r),w*(1+(pressure-1)*ramp))


def protect(r,a,t,alert):
    cap = np.maximum(r,2*t-r)
    if alert:
        cap = np.minimum(cap,guarded_cap(r))
    return a.clip(r,cap)


def tuned(y,t,w,r,changes,margin,protected,alert):
    """All arguments describe the outer training set. Ties favour less intervention."""
    high = y>=t
    if not high.any():
        return next(iter(changes)),0.
    err = abs(y-r)
    allowed = margin*np.average(err,weights=w)
    best = (0.,0.,0.)
    choice = next(iter(changes)),0.
    for k,d in changes.items():
        for step in STEPS[1:]:
            candidate = r+step*d
            if protected:
                candidate = protect(r,candidate,t,alert)
            delta = abs(y-candidate)-err
            mean = np.average(delta,weights=w)
            merit = (np.average(delta[high],weights=w[high]),mean,step)
            if mean<=allowed and merit<best:
                choice,best = (k,step),merit
    return choice


def select(y,t,group,weight,width,fold_predict,alert):
    """Fit students on each training block. fold_predict returns X_train,r_train,X_val,r_val."""
    block = groups(y,t,group)
    r = np.full(len(y),np.nan)
    dev = {k:np.full(len(y),np.nan) for k in (*PRESSURES,"ordinary")}
    for i in range(3):
        fit = np.flatnonzero(block!=i)
        val = np.flatnonzero(block==i)
        x,base,test,b = fold_predict(fit,val)
        r[val] = b
        for k in dev:
            model = student(x,y[fit],base,weight[fit],t,width,k)
            dev[k][val] = model.predict(test)
    if not all(np.isfinite(a).all() for a in [r,*dev.values()]):
        raise ValueError("Bad calibration table")
    candidates = {k:dev[k] for k in PRESSURES}
    out = {"residual_fixed":(4.,1.,False)}
    for name,bank,tol,project in [
            ("ordinary",{"ordinary":dev["ordinary"]},0.,False),
            ("residual",candidates,0.,False),
            ("residual_protected",candidates,0.,True),
            ("residual_relaxed",candidates,.01,False)]:
        k,s = tuned(y,t,weight,r,bank,tol,project,alert)
        out[name] = (k,s,project)
    return out


def refit(x,y,r,w,t,width,settings):
    return {k:student(x,y,r,w,t,width,k) for k in set(k for k,s,_ in settings.values() if s)}


def predict(models,settings,x,r,t,alert):
    moves = {k:model.predict(x) for k,model in models.items()}
    out = {}
    for name,(k,step,project) in settings.items():
        value = r+step*moves[k] if step else r.copy()
        out[name] = protect(r,value,t,alert) if project else value
    return out


def weighted(f,t,ratio):
    b = f.prob(t)
    half = (b+ratio*(1-b))*.5
    return f.quantile(np.where(half<=b,half,b+(half-b)/ratio).clip(0.,1.))
