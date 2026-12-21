"""An aligned bank and a one-deadline evaluator for P71. All fitting is offline."""
import numpy as np

from experiments.frontier import wmed
from experiments.projection import UniformBins
from experiments.replay import median
from experiments.stopping_users import features,scores
from experiments.time_game import Game,optimize


RATIOS = (.25,2.,8.,32.,128.,512.,2048.)
NAMES = ("free","expert","pool","round10","round100","q35","q65",
         *(f"w{i:g}" for i in RATIOS),"mirror_free","mirror_expert")
MODES = {"P71":"adaptive","P71_fixed":"fixed","P71_average":"average",
         "P71_prophet":"prophet","P71_linear":"linear"}


def actions(pool,r,e,t):
    """Exactly one deadline. Rows are independent at application time."""
    f = UniformBins(pool)
    r,e = (np.asarray(v,float) for v in (r,e))
    if (f.k!=101 or r.shape!=(f.n,) or e.shape!=r.shape or not np.isfinite([r,e]).all()
            or not np.isfinite(t)):
        raise ValueError("Incompatible pooled histograms or medians")
    p = median(pool).astype(float)
    return np.column_stack([r,e,p,np.round(p,1),np.round(p,2),f.quantile(.35),
            f.quantile(.65),wmed(f,t,RATIOS),np.clip(2*p-r,-.55,9.55),np.clip(2*p-e,-.55,9.55)])


class Rule:
    def __init__(self,weights,t):
        self.weights = np.array(weights,float)
        self.t = float(t)
        if (self.weights.shape!=(len(NAMES),) or not np.isfinite(self.weights).all()
                or (self.weights<0.).any() or abs(self.weights.sum()-1.)>1.e-9 or not np.isfinite(t)):
            raise ValueError("Invalid shared policy weights")

    def __call__(self,pool,r,e):
        return np.einsum("ij,j->i",actions(pool,r,e,self.t),self.weights)


def certificate(sol):
    """Enough to recompute the arithmetic upper bound given the supporting rows."""
    if sol.dual is None:
        return {}
    return dict(planes_mean=sol.planes[0],planes_high=sol.planes[1],
                mean_weights=sol.dual.dual[0],high_weights=sol.dual.dual[1],
                prices=sol.dual.prices,price_weights=sol.dual.scale)


def train(pool,mix,r,e,t,y,w,modes=None):
    if (np.shape(y)!=(len(r),) or np.shape(r)!=(len(y),3) or np.shape(e)!=np.shape(r)
            or pool.shape!=(len(r),3,101) or mix.shape!=pool.shape):
        raise ValueError("Panel alignment")
    np.testing.assert_array_equal(r,median(mix))
    s = scores(r,*features(mix,t))
    x = np.stack([actions(pool[:,j],r[:,j],e[:,j],t) for j in range(3)],axis=1)
    summary,weights,certs = [],{},{}
    for name in MODES if modes is None else modes:
        game = Game(x,y,w,y>=t,s,MODES[name])
        sol = optimize(game)
        weights[name] = sol.weights
        certs.update({f"{name}_{k}":v for k,v in certificate(sol).items()})
        check = Game(x,y,w,y>=t,s,"adaptive")
        actual = check.separate(sol.weights)[0] if check.ok else [np.nan]*2
        summary.append(dict(method=name,rows=len(y),high=int((y>=t).sum()),**sol.summary(),
              tested_all=actual[0]*check.units[0],tested_high=actual[1]*check.units[1],
              scale_all=check.units[0],scale_high=check.units[1],
              **{"weight_"+k:a for k,a in zip(NAMES,sol.weights)}))
    return summary,weights,certs


def apply(pool,r,e,t,coeff):
    """Apply fitted rules in batches. No outcomes, score arrays or future prefixes used."""
    if (np.shape(pool)!=(len(r),3,101) or np.shape(r)!=(len(r),3) or np.shape(e)!=np.shape(r)):
        raise ValueError("Test alignment")
    param = np.column_stack([Rule(v,t).weights for v in coeff.values()])
    out = np.empty((len(r),3,len(coeff)))
    for j in range(3):
        for a in range(0,len(r),8192):
            rows = slice(a,a+8192)
            x = actions(pool[rows,j],r[rows,j],e[rows,j],t)
            out[rows,j] = np.einsum("ij,jk->ik",x,param)
    return {k:out[:,:,i] for i,k in enumerate(coeff)}
