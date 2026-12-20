"""P16. A protected recalibration of three free-network predictions using prefix summaries."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.probe import design,fit,probe_size,expected
from experiments.quantile_rule import apply,calibration,ceiling


VIEWS=("P16","sign","raw","posterior","contrast","station","waveform")


def inputs(f,r,t,x,station):
    views=design(f,r,t,x,station)
    views["P16"]=views.pop("P15")
    core=views["posterior"]
    views["station"]=np.column_stack((core,station))
    views["waveform"]=np.column_stack((core,x))
    return views


def tree(x,y,r,w,loss):
    model=HistGradientBoostingRegressor(loss=loss,learning_rate=.07,max_iter=80,max_leaf_nodes=15,
            min_samples_leaf=30,l2_regularization=1.,early_stopping=False,random_state=3175)
    return model.fit(x,y-r,sample_weight=w/w.mean())


@dataclass
class Predictor:
    cutoff: float
    models: dict
    rule: object
    residuals: dict

    def forecast(self,f,r,spec,static):
        """Use only the current free posterior and the same deadline's inputs."""
        t=self.cutoff
        r=f.vector(r)
        top=ceiling(r,t)
        x=inputs(f,r,t,spec,static)
        def clip(a):
            return np.clip(a,r,top)
        out={}
        d=probe_size(f,r,t)
        scores={"mix":(expected(f,r,d),np.zeros(f.n))}
        for name,model in self.models.items():
            h,coef=model.predict(f,{"sign" if name=="sign" else "P15":x[name]})
            out[name]=clip(h.quantile(.5))
            scores[name]=expected(h,r,d),coef
            if name=="P16":
                out["q47"]=clip(h.quantile(.47))
                out["rank"]=apply(h,r,t,self.rule)
        for name,model in self.residuals.items():
            delta=model.predict(x["P16"])
            out[name+"_unprotected"]=r+delta
            out[name]=clip(r+delta)
            out[name+"_half"]=clip(r+.5*delta)
        return out,d,scores


def learn(f,r,t,spec,static,y,w):
    x=inputs(f,r,t,spec,static)
    models={}
    for name in VIEWS:
        key="sign" if name=="sign" else "P15"
        models[name]=fit(f,r,t,{key:x[name]},y,w,key)
    h,_=models["P16"].predict(f,{"P15":x["P16"]})
    rule,_,_=calibration(h,r,t).solve(w)
    residuals={name:tree(x["P16"],y,r,w,loss) for name,loss in
               (("squared","squared_error"),("absolute","absolute_error"))}
    return Predictor(t,models,rule,residuals)
