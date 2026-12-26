"""P146. Three-evaluation benchmark on existing forecasts and fixed external panels."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import knet_fit as jp
from experiments import knet_score
from experiments import mla_fit as us
from experiments import mla_forecast
from experiments import paired_seeds as seeds
from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.fresh_fit import artifact, read, Batches
from experiments.knet_score import context
from experiments.local_fit import build, infer
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_score import views
from experiments.reduced_policy import run_role
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.triplet import ORDERS


PRINCIPAL = ("S012","P145_3","P145_observed_3","P133_3","P133_pool_3")
CALENDARS = ("capped","uncapped")
SIZES = ("archive","pilot","full")


def raw_predictions(folder,uid,role,owner,device):
    """Recover six individual members. None are retrained or averaged at a new precision."""
    data = Batches(owner,device)
    st = owner.station(role.train)
    budget = jp.BUDGET
    ids = role.output()
    bank,checks = {},[]
    for head in ("mix","eqdgr"):
        orig,info = artifact(folder,head,uid,len(ids),budget.seeds)
        total = np.zeros_like(orig)
        for j,seed in enumerate(budget.seeds):
            net = build(head,st.shape[1],budget.width)
            net.load_state_dict(torch.load(folder/f"{head}_{seed}.pt",map_location="cpu",
                                           weights_only=True))
            net = net.eval().to(data.device)
            buf = np.empty_like(orig)
            for a in range(0,len(ids),32768):
                sl = slice(a,a+32768)
                buf[sl] = infer(net,data,ids[sl],st,budget.batch)
            bank[head,j] = buf
            total += buf
        total /= len(budget.seeds)
        np.testing.assert_array_equal(total,orig)
        checks.append(dict(fold=role.testfold,head=head,records=len(ids),run=uid,
                           hash=info["sha256"],pooled_MAE=float(np.mean(abs(total-orig)))))
    return bank,checks


def archive_feed(args):
    tag,s = args.tag,args.scale
    base = args.root/tag
    original = args.out/s/tag
    cfg = read(original/"run.json")
    args.batch,args.device = cfg["batch"],cfg["device"]
    seeds.checkout(args.study,tag,s,cfg["network_files"])
    ctx = seeds.context(tag,args.root)
    roles,uid,rid = seeds.check_run(args,ctx,cfg)
    spec,station = seeds.study_sample(tag,args.root,ctx)
    wave,_ = seeds.motion(base,len(station))
    raw = seeds.raw_features(base)
    load = seeds.provider(base,tag,args.study.resolve(),False)
    with np.load(base/"meta.npz") as z:
        site = seeds.keys(ctx["station"],z["family"])
        factor = torch.from_numpy(z["phys_factor"].astype("f4"))
    saved = None
    if s=="archive":
        with np.load(base/"check_prefix_extended.npz") as z:
            saved = z["mix"]
    def iterate():
        for role in roles:
            seeds.verify_split(ctx,role)
            k = role.testfold
            earlier = seeds.verify(original/f"fold{k}",rid,k)
            info,old = seeds.parent(args,role,uid,rid)
            path = args.root/"seeds"/s/tag/f"fold{k}"
            prior,_ = seeds.existing(path,role,info,old)
            with TemporaryDirectory(dir=args.root) as tmp:
                bank,means = seeds.predict(args,role,uid,raw,load,factor,Path(tmp))
                checks = seeds.fold_checks(role,bank,means,saved)
                if checks!=earlier["checks"]:
                    raise ValueError("P69 member replay differed")
                seeds.verify_original(args,role,rid,{key:bank[v] for key,v in seeds.SOURCES.items()})
                ix = role.panel
                labels = tuple(ctx[x][ix] for x in ("y","seq","ev"))
                yield role,role.test,bank,labels,prior,checks
                del bank
    if s=="archive":
        with np.load(base/"compact_prefix.npz") as z:
            refs = {k:z[k] for k in ("mix","P58","P58_tilt","P58_half")}
        with np.load(base/"connections_prefix.npz") as z:
            np.testing.assert_array_equal(refs["mix"],z["mix"])
            refs.update({k:z[k] for k in ("P66","ordinary")})
        np.testing.assert_array_equal(saved,refs["mix"])
    else:
        from experiments.fresh_split import clean
        ctx["keep"] = clean(args.root,tag,ctx["fold"])
        with np.load(args.fresh/s/tag/"forecasts_matched.npz") as z:
            refs = {k:z[k] for k in ("mix","P58","P66","P58_tilt","P58_half","ordinary","free15")}
    return refs,(site,station,spec,wave),iterate(),[(s,ctx,slice(None))]


def external_feed(study,tag,scale):
    jp.configure(study)
    if tag==jp.TAG:
        root,split = jp.ROOT,scale
        uid,meta,roles = jp.check(root,study,split)
        signals = knet_score.signals(root/"data",meta)
        loader = jp.Inputs
    else:
        root,pins = (MODEL,EXTRA) if scale=="uncapped" else (us.ROOT,us.PUBLIC)
        uid,meta,role0 = us.check(root,study,pins)
        roles,split = [role0],us.SPLIT
        signals = mla_forecast.signals(root/"data",meta["station"],meta["family"],meta["static"])
        loader = us.Inputs
    place = root/split
    device = read(place/"run.json")["device"]
    owner = loader(root/"data",meta,device)
    with np.load(place/"forecasts.npz") as z:
        rows = z["rows"]
        np.testing.assert_array_equal(rows,np.sort(np.concatenate([x.test for x in roles])))
        refs = {key:z[key] for key in ("mix","eqdgr","pool","free15","ordinary",
                                        "P58","P66","P58_tilt","P58_half")}
        test = {k:v[rows] for k,v in meta.items()}
        if tag==jp.TAG:
            subsets = [(scale,context(test,z["fold"],jp.T),slice(None))]
        else:
            subsets = [(label,context(part,np.zeros(ix.sum(),int),us.T),ix)
                       for label,part,ix in views(test,scale=="uncapped")]
    def iterate():
        for role in roles:
            k = role.testfold
            pos = np.searchsorted(rows,role.test)
            np.testing.assert_array_equal(rows[pos],role.test)
            folder = place/f"fold{k}"
            bank,checks = raw_predictions(folder,uid,role,owner,device)
            for key in ("mix","eqdgr"):
                orig,_ = artifact(folder,key,uid,len(role.output()),jp.BUDGET.seeds)
                np.testing.assert_array_equal(median(orig[len(role.panel):]),refs[key][pos])
            labels = tuple(meta[name][role.panel] for name in ("mag","cluster","event"))
            yield role,pos,bank,labels,None,checks
    return refs,signals,iterate(),subsets


def with_full(root,tag,s,refs):
    path = root/"exchange"/s/tag/"predictions.npz"
    with np.load(path) as file:
        refs["P145"] = file["P145"]
    if tag==us.TAG:
        base = (MODEL if s=="uncapped" else us.ROOT)/us.SPLIT/"forecasts.npz"
    else:
        base = root/"yardstick"/s/tag/"selected.npz"
    with np.load(base) as file:
        refs.update({k:file[k] for k in ("P133","P133_pool")})


def assignment_scores(tag,scale,ctx,out,refs):
    hi,y = ctx["high"],ctx["y"]
    rows = []
    for order in ORDERS:
        who = "S"+order
        for suffix,base in (("","mix"),("_pool","own_pool"),("_mean","own_mean"),
                            ("_anchor","anchor"),("_tilt","tilt"),("_half","half")):
            other = out[who+suffix] if suffix else refs["mix"]
            for j,d in enumerate(DURATIONS):
                loss = abs(out[who][:,j]-y)
                ref = abs(other[:,j]-y)
                delta = loss-ref
                rows.append(dict(catalogue=tag,scale=scale,assignment=who,reference=base,
                                 seconds=d,records=len(y),high_n=int(hi.sum()),MAE=loss.mean(),
                                 high_MAE=loss[hi].mean(),reference_MAE=ref.mean(),
                                 reference_high=ref[hi].mean(),d_MAE=delta.mean(),
                                 d_tail=delta[hi].mean(),point_pass=delta.mean()<=0.
                                 and delta[hi].mean()<0.))
    return pd.DataFrame(rows)


def evaluate(tag,scale,dest,ctx,refs,out):
    refs = dict(refs)
    for suffix in ("pool","mean","anchor","tilt","half"):
        refs["S012_"+suffix] = out["S012_"+suffix]
    methods = {k:v for k,v in out.items() if k not in refs and
               (k.startswith("P") or k=="S012")}
    report(tag,scale,ctx,refs,methods,{k:3 for k in methods},dest,PRINCIPAL)
    comp = assignment_scores(tag,scale,ctx,out,refs)
    comp.to_csv(dest/f"{tag}_seeds.csv",index=False,float_format="%.17g")
    from experiments.paired_profiles import comparisons
    head = pd.DataFrame(comparisons(tag,ctx,methods,("P145_3","S012"),tuple(methods)))
    head.insert(1,"scale",scale)
    head.to_csv(dest/f"{tag}_direct.csv",index=False,float_format="%.17g")


def run(args):
    tag,s,dest = args.tag,args.scale,args.dest
    if s in SIZES:
        refs,signals,jobs,sets = archive_feed(args)
    else:
        refs,signals,jobs,sets = external_feed(args.study,tag,s)
    with_full(args.root,tag,s,refs)
    n = len(refs["mix"])
    folder = args.root/"reduced"/s/tag
    seen = np.zeros(n,int)
    out,decisions,profiles,nets = {},[],[],[]
    start = monotonic()
    for role,te,bank,labels,prior,checked in jobs:
        if (te.shape!=role.test.shape or np.any((te<0)|(te>=n))
                or len(labels[0])!=len(role.panel)):
            raise ValueError("Inconsistent test indices")
        k = role.testfold
        points,settings,fit = run_role(tag,role,bank,labels,signals,folder/f"fold{k}",prior)
        for name,pred in points.items():
            if name not in out:
                out[name] = np.full((n,3),np.nan)
            out[name][te] = pred
        np.add.at(seen,te,1)
        decisions.extend(fit)
        profiles.extend(settings)
        nets.extend(checked)
        print(tag,s,k,len(te),round(monotonic()-start,2),flush=True)
        del bank
    if not np.all(seen==1) or not all(np.isfinite(x).all() for x in out.values()):
        raise ArithmeticError("The folds do not cover the test set exactly once")
    save(folder,"selected",**{k:out[k] for k in PRINCIPAL})
    (dest/s).mkdir(exist_ok=True,parents=True)
    for name,log in (("decisions",decisions),("profiles",profiles),("network",nets)):
        pd.DataFrame(log).to_csv(dest/s/f"{tag}_{name}.csv",index=False,float_format="%.17g")
    for label,ctx,ix in sets:
        evaluate(tag,label,dest/label,ctx,{k:v[ix] for k,v in refs.items()},
                 {k:v[ix] for k,v in out.items()})


if __name__=="__main__":
    parser = seeds.arguments()
    parser.add_argument("--dest",type=Path,default=Path("results/reduced"))
    for opt in parser._actions:
        if opt.dest=="tag":
            opt.choices = (*THRESHOLDS,jp.TAG,us.TAG)
        if opt.dest=="scale":
            opt.choices = (*SIZES,*jp.SPLITS,*CALENDARS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.tag==jp.TAG and args.scale in jp.SPLITS:
            with knet_score.register(jp.T):
                run(args)
        elif args.tag==us.TAG and args.scale in CALENDARS:
            with mla_forecast.register():
                run(args)
        elif args.tag in THRESHOLDS and args.scale in SIZES:
            run(args)
        else:
            parser.error("Unknown dataset and scale combination")
