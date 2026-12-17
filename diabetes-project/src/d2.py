"""One locked campaign. A completed campaign is read-only on subsequent calls."""
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from .d1_finalize import verify
from .d1 import (BASE, ROOT, OUT, MODELS, LEVELS, ZERO, F, Y, save_json, digest,
                 timestamp, fit, frozen_scores, diagnose, fit_em, fit_iw, metric,
                 fit_updates, decision_log, label_indices, sample_summary, bootstrap_counts)
from .study_data import load_cohorts, split_domains

D = OUT/"rq2/d2"
PIN = "d7fd5bb5ceeca9232a1a30afe3ae7d61b29b30e4bfce8947fcec70f55efa0861"
MAN = OUT/"manifests/rq1.json"
SPLIT = OUT/"manifests/splits.csv"


def guard():
    c = verify()
    if c["pipeline_hash"] != PIN:
        raise ValueError("Not the D1 release")
    if digest(MAN) != "abcce9a759dbc8534ebbd4404789505051b35ff2e9e60bb737b0ee36cab5a096" or digest(SPLIT) != "895850ad684513b018865ce07e8adb98bd6f9da824be74b272a55a851dd9ae0d":
        raise ValueError("Phase 1 manifests changed")
    data = json.loads(MAN.read_text())["data_sha256"]
    for name,sha in data.items():
        if digest(ROOT/name) != sha:
            raise ValueError(name)
    return c,dict(pipeline_hash=PIN,runner=digest(Path(__file__)),sources=data,
                  split=digest(SPLIT),manifest=digest(MAN),domain_index=4,
                  bootstrap="1000 paired test household draws, seed 42; fixed fits; log loss, Brier")


def domain():
    nh,ifls,_ = load_cohorts(ROOT,BASE)
    d = list(split_domains(nh,ifls,BASE))[-1]
    ref = pd.read_csv(SPLIT)
    assert d.name=="IFLS5"
    for row in d.manifest():
        old = ref[(ref.target==d.name)&(ref.role==row["role"])].iloc[0]
        assert old.ordered_index_sha256 == row["ordered_index_sha256"]
        assert old.n==row["n"] and old.positive==row["positive"]
    return d


def setup(d,model):
    s,t,h = d.source,d.target_train,d.target_test
    groups = t.index.get_level_values("hhid14")
    pipe = fit(BASE,model,s,F)
    train,test = [frozen_scores(pipe,a[F]) for a in (t,h)]
    shift = diagnose(s[F],t[F],frozen_scores(pipe,s[F]).p,train.p,source_y=s[Y],target_groups=groups)
    shift.assign(model=model).to_csv(D/f"shift_{model}.csv",index=False)
    # Zero-information peers only for the retrospective oracle.
    pred = {"M0":test.p}
    diag = []
    for m in [fit_em(train.p,s[Y].mean()),fit_iw(s[F],s[Y],t[F],BASE,model,target_groups=groups)]:
        diag.append(dict(method=m.method,status=m.status,reason=m.reason,**m.diagnostics))
        if m.status=="ok":
            pred[m.method] = m.predict(h[F] if m.pipeline is not None else test.p)
    pd.DataFrame(diag).to_csv(D/f"zero_{model}.csv",index=False)
    pred["Target-trained"] = frozen_scores(fit(BASE,model,t,F),h[F]).p
    return train,test,pred


def losses(y,p):
    q = np.clip(p,1e-6,1-1e-6)
    return np.array([-(y*np.log(q)+(1-y)*np.log1p(-q)),(p-y)**2])


def draw(d,model,cache,c,rep,n):
    train,test,constant = cache
    pos = label_indices(len(d.target_train),n,4,rep,c["seed"])
    local = d.target_train.iloc[pos]
    y = local[Y].to_numpy(int)
    groups = local.index.get_level_values("hhid14").to_numpy()
    path = fit_updates(train.subset(pos),y,groups=groups if n else None,
                       representative_seed=c["closed_testing"]["representative_seed"])
    tag = dict(target=d.name,model=model,repetition=rep,n_labels=n,seed=f"42-4-{rep}")
    sample = dict(tag,**sample_summary(pos,y,groups),released_rate=y.mean() if n else np.nan,
                  source_rate=d.source[Y].mean())
    sample["prevalence_delta"] = sample["released_rate"]-sample["source_rate"]
    info = decision_log(path,c["alpha"])
    if not n:
        info.update(selected=c["zero_default"],fallback="")
    assert info["units"] == sample["households"]
    log = dict(**tag,alpha=c["alpha"],**info)
    preds = {k:v for k,v in constant.items() if not n or k not in ZERO[1:]}
    if n:
        for m in LEVELS[1:]:
            if path.candidates[m].available:
                preds[m] = path.predict(test,m)
        for m,a in [("Local-only",local),("Pooled",pd.concat([d.source,local]))]:
            if a[Y].nunique()<2:
                continue
            try:
                preds[m] = fit(BASE,model,a,F).predict_proba(d.target_test[F])[:,1].astype(float)
            except (ValueError,ConvergenceWarning,np.linalg.LinAlgError) as exc:
                sample[m+"_error"] = str(exc)[:180]
    # No test outcome enters any update, selection or baseline fit.
    truth = d.target_test[Y].to_numpy(int)
    scores = {k:metric(truth,v) for k,v in preds.items()}
    peers = LEVELS if n else ZERO
    oracle = min((m for m in peers if m in scores),key=lambda m:scores[m]["log_loss"])
    rows,errors = [],[]
    def add(method,eff,reason=""):
        row = dict(**tag,method=method,effective=eff,reason=reason,status="fallback" if reason else "ok")
        if eff in scores:
            row.update(scores[eff])
            if eff in peers and method!="Pooled":
                row["regret"] = row["log_loss"]-scores[oracle]["log_loss"]
            errors.append(losses(truth,preds[eff]))
        else:
            row["status"]="unavailable"
            errors.append(np.full((2,len(truth)),np.nan))
        rows.append(row)
    for m in LEVELS:
        add(m,*path.resolve(m))
    add("Adaptive",info["selected"],info["fallback"])
    add("Target-trained","Target-trained")
    add("Pooled","Pooled" if n else "M0","fit_failed" if n and "Pooled" not in preds else "")
    add("Local-only","Local-only","" if "Local-only" in preds else
        ("no_labels" if not n else "single_class" if len(set(y))<2 else "fit_failed"))
    if not n:
        for m in ZERO[1:]:
            add(m,m,"" if m in preds else "see_zero_diagnostics")
    add("Oracle",oracle)
    return sample,log,rows,errors


def validate_files(files):
    for name,sha in files.items():
        if digest(D/name)!=sha:
            raise ValueError(name)


def run():
    if not __debug__:
        raise RuntimeError("Assertions required")
    c,key = guard()
    D.mkdir(exist_ok=True,parents=True)
    marker = D/"campaign.json"
    if marker.exists():
        if json.loads(marker.read_text())!=key:
            raise ValueError("Campaign mismatch")
    else:
        with marker.open("x") as f:
            json.dump(key,f,indent=2)
    complete = D/"complete.json"
    if complete.exists():
        validate_files(json.loads(complete.read_text())["files"])
        print("Already complete")
        return
    d = domain()
    w = bootstrap_counts(d.target_test.index.get_level_values("hhid14"),1000,c["seed"]).astype(float)
    w /= w.sum(axis=1,keepdims=True)
    start = time.time()
    batches = D/"batches"
    batches.mkdir(exist_ok=True)
    files = {"campaign.json":digest(marker)}
    for i,model in enumerate(MODELS):
        cache = setup(d,model)
        for kind in ["shift","zero"]:
            name = f"{kind}_{model}.csv"
            files[name] = digest(D/name)
        def task(pair):
            return draw(d,model,cache,c,*pair)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for first in range(0,100,10):
                stem = f"batches/{i}_{first}_"
                stamp = D/(stem+"done.json")
                if not stamp.exists():
                    pairs = [(r,n) for r in range(first,first+10) for n in c["development"]["budgets"]]
                    samples,logs,rows,errors = zip(*pool.map(task,pairs))
                    frames = dict(samples=samples,decisions=logs,metrics=sum(rows,[]))
                    batch = {}
                    for kind,items in frames.items():
                        name = stem+kind+".parquet"
                        pd.DataFrame(items).to_parquet(D/name,index=False,compression="zstd")
                        batch[name]=digest(D/name)
                    boot = np.concatenate(errors) @ w.T
                    np.testing.assert_allclose(boot[:,:,0],pd.DataFrame(frames["metrics"])[["log_loss","brier"]],atol=1e-10)
                    name = stem+"paired.npy"
                    np.save(D/name,boot)
                    batch[name]=digest(D/name)
                    save_json(stamp,batch)
                batch = json.loads(stamp.read_text())
                validate_files(batch)
                files.update(batch)
                print(timestamp(),model,first,flush=True)
    assert guard()[1]==key
    save_json(complete,dict(files=files,utc=timestamp(),seconds=time.time()-start,pipeline_hash=PIN))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
