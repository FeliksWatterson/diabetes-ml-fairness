"""Post-processing only. No refit of any supervised update or D2 decision."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit, roots_hermitenorm
from scipy.optimize import brentq
from .d1 import (D as D1, ROOT, OUT, MODELS, METRICS, F, Y, BASE, fit, fit_iw, fit_pi,
                 frozen_scores, PREVALENCE_FACTORS, bootstrap_counts, evaluate, summarize,
                 save_json, digest, timestamp)
from .d2 import D as D2, domain, PIN
from .d2_report import verify_report
from .utils import get_calibration_bins

R3,R4 = OUT/"rq3",OUT/"rq4"
B = [0,25,50,100,200,400,800]
KEY = ["target","model","method"]
MANIFEST = R3/"phase5.json"


def first(rates,sustained=False):
    values = np.asarray(rates)>=.8
    if sustained:
        values = np.logical_and.accumulate(values[::-1])[::-1]
    return next((n for n,ok in zip(B,values,strict=True) if ok),None)


def wilson(p,n=100):
    a = 1.96**2/n
    center = (p+a/2)/(1+a)
    half = np.sqrt(a*(p*(1-p)+a/4))/(1+a)
    return max(0.,center-half),min(1.,center+half)


def classify(m):
    cols = ["target","model","n_labels","repetition"]
    a = m[m.method=="Adaptive"].merge(m[m.method=="M0"][cols+["auroc"]],on=cols,
                                      suffixes=("","_M0"),validate="1:1")
    ok = a.status.eq("ok")
    a["joint"] = ok & a.o_e.between(.9,1.1) & a.calibration_slope.between(.8,1.2)
    a["gain"] = a.auroc-a.auroc_M0
    a["discrimination"] = ok & a.gain.ge(.01)
    return a


def budgets():
    rng = np.random.default_rng(42)
    ids = rng.integers(100,size=(10000,100))
    rows,limits,dist,draws = [],[],[],[]
    for stage,path in [("D1",D1),("D2",D2)]:
        a = classify(pd.read_parquet(path/"metrics.parquet")).assign(stage=stage)
        assert len(a)==(5600 if stage=="D1" else 1400)
        draws.append(a)
        for (target,model),g in a.groupby(["target","model"]):
            tag = dict(stage=stage,target=target,model=model)
            for criterion in ["joint","discrimination"]:
                x = g.pivot(index="repetition",columns="n_labels",values=criterion)[B]
                assert x.shape==(100,7) and not x.isna().any().any()
                rates = x.mean().values
                for n,p in zip(B,rates):
                    lo,hi = wilson(p)
                    sub = g[g.n_labels==n]
                    rows.append(dict(**tag,criterion=criterion,n_labels=n,success=round(100*p),
                                     total=100,rate=p,low=lo if n else p,high=hi if n else p,
                                     failed=sub.status.ne("ok").sum(),mean_gain=sub.gain.mean()))
                simulated = x.to_numpy()[ids].mean(axis=1)
                for sustained in [False,True]:
                    passed = simulated>=.8
                    if sustained:
                        passed = np.logical_and.accumulate(passed[:,::-1],axis=1)[:,::-1]
                    winner = np.where(passed.any(axis=1),np.argmax(passed,axis=1),len(B))
                    row = dict(**tag,criterion=criterion,sustained=sustained)
                    limits.append(dict(**row,n_star=first(rates,sustained),not_reached_probability=(winner==7).mean()))
                    for j,n in enumerate([*B,"not_reached"]):
                        dist.append(dict(**row,budget=n,probability=(winner==j).mean()))
    pd.concat(draws).to_parquet(R3/"draws.parquet",index=False)
    pd.DataFrame(rows).to_csv(R3/"success.csv",index=False)
    pd.DataFrame(dist).to_csv(R3/"stability.csv",index=False)
    table = pd.DataFrame(limits)
    table["n_star"] = table.n_star.astype("Int64")
    table.to_csv(R3/"budgets.csv",index=False,na_rep="not_reached")


def riley(p,oe,auc,z,intercept=0,slope=1,width=.2,weights=None):
    # Exact log-scale inversion, with package's 0.0001 grid also reported.
    se = np.arcsinh(width/(2*oe))/1.96
    n1 = np.ceil((1-p)/(p*se**2))
    grid = np.ceil((1-p)/(p*(np.ceil(se*1e4)/1e4)**2))
    q = expit(intercept+slope*z)
    w = q*(1-q)
    center = np.average(z,weights=w if weights is None else w*weights)
    info = np.average(w*(z-center)**2,weights=weights)
    n2 = np.ceil((3.92/.2)**2/info)
    t = (1-auc)/(2-auc)+auc/(1+auc)
    u = (.1/3.92)**2*p*(1-p)/(auc*(1-auc))
    n3 = np.ceil((t/2+np.sqrt((t/2)**2+4*u*(1-t)))/(2*u))
    return dict(oe=int(n1),oe_package=int(grid),slope=int(n2),auroc=int(n3))


def example():
    x,w = roots_hermitenorm(300)
    sizes = riley(.018,1,.8,-5+2.5*x,width=1,weights=w)
    expected = dict(oe_package=905,slope=4544,auroc=4252)
    if any(abs(sizes[k]-v) > (.005*v if k=="slope" else 0) for k,v in expected.items()):
        raise ValueError("pmvalsampsize check failed")
    return dict(reference=expected,quadrature=sizes)


def planning(model,y,p,values):
    z = logit(np.clip(p,1e-6,1-1e-6))
    prev = y.mean()
    slope = values["calibration_slope"]
    intercept = brentq(lambda b:expit(b+slope*z).mean()-prev,-60,60)
    rows = []
    for assumption,b,s in [("observed",intercept,slope),("unit_slope_reference",0.,1.)]:
        sizes = riley(prev,values["o_e"],values["auroc"],z,b,s)
        sizes["overall"] = max(sizes[k] for k in ["oe","slope","auroc"])
        for k,n in sizes.items():
            rows.append(dict(model=model,assumption=assumption,metric=k,N=n,events=n*prev,prevalence=prev,
                             anticipated_oe=values["o_e"],anticipated_auc=values["auroc"],intercept=b,
                             slope=s,lp_mean=z.mean(),lp_sd=z.std(ddof=1),width={"auroc":.1,"overall":None}.get(k,.2)))
    return rows


def household_bounds(model,boot,y,p,weights):
    # Evaluation only. Recover affine scores from archived summaries, never fit a model.
    # Verify against the entire metric vector. Leave M3 and ambiguous scores unknown.
    a = pd.read_parquet(R3/"draws.parquet")
    a = a[(a.stage=="D2") & (a.model==model)]
    m0 = (boot[1:,1]>=.9)&(boot[1:,1]<=1.1)&(boot[1:,3]>=.8)&(boot[1:,3]<=1.2)
    rows = []
    assert np.all((p>1e-6)&(p<1-1e-6))
    z = logit(p)
    events = weights[1:] @ y.astype(float)
    any_possible = np.zeros(1000,bool)
    any_guaranteed = np.zeros(1000,bool)
    for n,g in a.groupby("n_labels"):
        valid = g.status.eq("ok")
        fixed = (valid & g.effective.eq("M0")).sum()
        known = fixed*m0
        scores,scales = [],[]
        for _,r in g[valid & g.effective.isin(["M1","M2"])].iterrows():
            scale = 1. if r.effective=="M1" else boot[0,3]/r.calibration_slope
            if not np.isfinite(scale) or abs(scale)>20 or scale==0:
                continue
            t = z*scale
            offset = brentq(lambda b:expit(t+b).sum()-y.sum()/r.o_e,-500,500)
            q = expit(t+offset)
            if q.min()<=1e-6 or q.max()>=1-1e-6:
                continue
            if not np.allclose(evaluate(y,q,weights[:1])[0],r[METRICS].to_numpy(float),rtol=0,atol=1e-7):
                continue
            scores.append(q)
            scales.append(scale)
        if scores:
            oe = events[:,None]/(weights[1:] @ np.array(scores).T)
            slope = boot[1:,3,None]/np.array(scales)
            known = known+((oe>=.9)&(oe<=1.1)&(slope>=.8)&(slope<=1.2)).sum(axis=1)
        unknown = valid.sum()-fixed-len(scores)
        lower = known/100
        upper = (known+unknown)/100
        any_possible |= upper>=.8
        any_guaranteed |= lower>=.8
        rows.append(dict(model=model,n_labels=n,m0_joint_fraction=m0.mean(),
                         restored=len(scores),unknown=unknown,by_n_lower=any_guaranteed.mean(),
                         by_n_upper=any_possible.mean(),
                         guaranteed_pass=(lower>=.8-1e-12).mean(),possible_pass=(upper>=.8-1e-12).mean()))
    return rows


def supplement():
    d = domain()
    train,test = d.target_train,d.target_test
    y = test[Y].to_numpy(int)
    weights = bootstrap_counts(test.index.get_level_values("hhid14"),1000,42)
    stored = pd.read_csv(D2/"summary.csv")
    internal = pd.read_csv(OUT/"rq1/internal_validation.csv")
    ztables = [pd.read_csv(D1/"zero.csv")]
    diags = [pd.read_csv(D1/"zero_diagnostics.csv")]
    bins = [pd.read_csv(D1/"zero_bins.csv")]
    sizes,bounds = [],[]
    for model in MODELS:
        tag = dict(model=model,target=d.name)
        # Restore source-only probabilities, never call the adaptive runner.
        pipe = fit(BASE,model,d.source,F)
        u,v = [frozen_scores(pipe,t[F]).p for t in (train,test)]
        pred = {"M0":v}
        saved = pd.read_csv(D2/f"zero_{model}.csv")
        diags.append(saved.assign(**tag))
        baseline = internal[(internal.target==d.name)&(internal.model==model)]
        diag = [dict(method="M0",status="ok",**{"heldout_"+r.metric:r.estimate for r in baseline.itertuples()})]
        assert saved.loc[saved.method=="U0-EM","status"].item()=="unavailable"
        iw = fit_iw(d.source[F],d.source[Y],train[F],BASE,model,target_groups=train.index.get_level_values("hhid14"))
        assert iw.status==saved.loc[saved.method=="U0-IW","status"].item()=="ok"
        pred[iw.method] = iw.predict(test[F])
        for f in PREVALENCE_FACTORS:
            anchor = fit_pi(u,train[Y].mean(),factor=f,provenance="oracle_train")
            name = f"U0-pi-{f}"
            assert abs(anchor.diagnostics["achieved_mean"]-anchor.diagnostics["estimated_prevalence"])<1e-10
            diag.append(dict(method=name,status=anchor.status,offset=anchor.offset,**anchor.diagnostics))
            pred[name] = anchor.predict(v)
        diags.append(pd.DataFrame(diag).assign(**tag))
        results = []
        for name,p in pred.items():
            b = evaluate(y,p,weights)
            if name in ("M0","U0-IW"):
                ref = stored[(stored.model==model)&(stored.method==name)&(stored.n_labels==0)]
                np.testing.assert_allclose(b[0],ref[METRICS].to_numpy()[0],atol=1e-9,rtol=0)
            if name=="M0":
                base = b
                sizes.extend(planning(model,y,p,dict(zip(METRICS,b[0]))))
                bounds.extend(household_bounds(model,b,y,p,weights))
            for comparison,values in [("level",b),("minus_M0",b-base)]:
                results.extend(dict(method=name,comparison=comparison,**r) for r in summarize(values,.95))
            bins.append(get_calibration_bins(y,p).assign(method=name,**tag))
        ztables.append(pd.DataFrame(results).assign(**tag))
    pd.DataFrame(bounds).to_csv(R3/"household_bounds.csv",index=False)
    plan = pd.DataFrame(sizes)
    plan.to_csv(R3/"riley.csv",index=False)
    limits = pd.read_csv(R3/"budgets.csv")
    primary = limits[(limits.stage=="D2")&~limits.sustained].pivot(index="model",columns="criterion",values="n_star")
    primary.join(plan[(plan.metric=="overall")&(plan.assumption=="observed")].set_index("model")[["N","events"]]).to_csv(R3/"comparison.csv")
    for items,name in [(ztables,"metrics"),(diags,"diagnostics"),(bins,"bins")]:
        table = pd.concat(items,ignore_index=True)
        table["stage"] = np.where(table.target=="IFLS5","D2","D1")
        table.to_csv(R4/f"{name}.csv",index=False)
    t = pd.concat(ztables,ignore_index=True)
    r = t[t.comparison=="level"].pivot(index=KEY,columns="metric",values="estimate").reset_index()
    priors = pd.concat(diags,ignore_index=True)[KEY+["status","reason","factor","estimated_prevalence","provenance"]]
    comparison = priors.merge(r,on=KEY,how="left",validate="1:1")
    comparison.to_csv(R4/"comparison.csv",index=False)
    comparison[comparison.factor.notna()].to_csv(R4/"sensitivity.csv",index=False)
    reduced = []
    for k in ["abs_log_oe","abs_intercept"]:
        a = r[KEY+[k]].merge(r[r.method=="M0"][KEY[:2]+[k]],on=KEY[:2],suffixes=("","_M0"))
        ref = a[k+"_M0"]
        reduced.append(a[KEY].assign(metric=k,error=a[k],baseline=ref,reduction=ref-a[k],
                                      recovery=(ref-a[k])/ref.where(ref>1e-6)))
    pd.concat(reduced).to_csv(R4/"recovery.csv",index=False)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify_report()
    for folder in [R3,R4]:
        folder.mkdir(exist_ok=True)
    save_json(R3/"example.json",example())
    budgets()
    supplement()
    verify_report()
    print(pd.read_csv(R3/"comparison.csv").to_string(index=False))


if __name__=="__main__":
    main()
