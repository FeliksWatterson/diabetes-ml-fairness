"""Finalize D1 once. Subsequent calls verify the locked release."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
from .d1 import (D, ROOT, SPEC, MODELS, BASE, ZERO, METRICS, signature,
                 digest, timestamp, save_json)

LOCK = D / "pipeline_v1.json"
ARM = ["target", "model"]
CELL = ARM + ["n_labels"]
K = CELL + ["repetition"]
EPS = 1e-12


def tune(frame, column, choices):
    # Equal weight per cell, then per domain. Require a complete paired grid.
    rows = []
    for value in choices:
        part = frame[frame[column] == value]
        if part.duplicated(K).any():
            raise ValueError("duplicate draw")
        if len(part) != len(frame[K].drop_duplicates()) or part.regret.isna().any():
            if column == "alpha":
                raise ValueError("incomplete alpha grid")
            continue
        cells = part.groupby(CELL)[["regret", "log_loss"]].mean()
        rows.append({column: value, "regret": cells.regret.mean(),
                     "worst": cells.regret.groupby(level=0).mean().max(),
                     "log_loss": cells.log_loss.mean()})
    grid = pd.DataFrame(rows)
    tied = grid[grid.regret <= grid.regret.min() + EPS]
    best = tied.sort_values("worst", kind="stable").index[0]
    grid["chosen"] = grid.index == best
    return grid.at[best, column], grid


def select(dec, metrics):
    z = metrics[(metrics.n_labels == 0) & metrics.method.isin(ZERO)]
    out, folds = {}, []
    for data, col, choices in [(dec,"alpha",SPEC["alpha"]), (z,"method",ZERO)]:
        out[col], grid = tune(data,col,choices)
        grid.to_csv(D/f"grid_{col}.csv",index=False)
        for domain in SPEC["domains"]:
            winner,_ = tune(data[data.target != domain],col,choices)
            held = data[(data.target == domain) & (data[col] == winner)]
            folds.append(dict(held_out=domain,parameter=col,value=winner,
                              regret=held.regret.mean(),log_loss=held.log_loss.mean()))
    pd.DataFrame(folds).to_csv(D/"stability.csv",index=False)
    a = dec[dec.alpha == out["alpha"]].copy()
    a["effective"] = a.selected
    a["reason"] = a.fallback.fillna("")
    a["status"] = np.where(a.reason == "", "ok", "fallback")
    a["method"] = "Adaptive"
    b = z[z.method == out["method"]].assign(method="Adaptive")
    return out, pd.concat([metrics,a[metrics.columns],b],ignore_index=True)


def read_batches():
    manifest = json.loads((D/"complete.json").read_text())
    if manifest["inputs"] != signature() or manifest["smoke"]:
        raise ValueError("D1 inputs changed")
    folders = [D/f"{i}_{m.split()[0]}" for i in range(4) for m in MODELS]
    for f in folders:
        for i in range(0,100,10):
            files = json.loads((f/f"batch{i}.json").read_text())
            assert set(files) == {f"{k}{i}.parquet" for k in ["metrics","samples","decisions"]}
            for file,sha in files.items():
                assert digest(f/file) == sha
    for kind in ["shift","zero","zero_diagnostics"]:
        table = pd.concat([pd.read_csv(f/(kind+".csv")) for f in folders],ignore_index=True)
        assert table.groupby(ARM).ngroups == 8
        table.to_csv(D/(kind+".csv"),index=False)
    def load(kind):
        return pd.concat([pd.read_parquet(f/f"{kind}{i}.parquet") for f in folders
                          for i in range(0,100,10)],ignore_index=True)
    return load("samples"),load("decisions"),load("metrics")


def validate(s,a,m):
    expected = pd.MultiIndex.from_product([SPEC["domains"],MODELS,SPEC["budgets"],range(100)],names=K)
    assert s.set_index(K).index.sort_values().equals(expected.sort_values())
    assert (s.n_positive + s.n_negative == s.n_labels).all()
    assert s.groupby(["target","n_labels","repetition"]).sample_hash.nunique().eq(1).all()
    assert s[s.n_labels == 0].released_rate.isna().all()
    assert len(a)==24000 and len(m)==46400
    assert not m.duplicated(K+["method"]).any()
    assert m.groupby(K).size().reindex(expected).eq(np.where(expected.get_level_values(2)==0,10,8)).all()
    assert a.groupby(K).size().reindex(expected[expected.get_level_values(2)>0]).eq(5).all()
    for frame in (m,a):
        assert frame.regret.dropna().ge(-EPS).all()
    assert np.isfinite(a.log_loss).all()
    # Independently replay the recorded sequence, including explicit fallbacks.
    replay = a.full.copy()
    for step in reversed(range(3)):
        stop = a[f"step{step}_p_value"] >= a.alpha
        replay.loc[stop] = a.loc[stop,f"step{step}_null"]
    replay.loc[a.fallback.fillna("").ne("")] = "M0"
    assert replay.eq(a.selected).all()
    peer = m[m.method.isin(["M0","M1","M2","M3",*ZERO])]
    best = peer.groupby(K).log_loss.min()
    assert np.allclose(best,m[m.method=="Oracle"].set_index(K).log_loss.reindex(best.index))
    assert np.allclose(a.log_loss-best.reindex(a.set_index(K).index).to_numpy(),a.regret)
    paired = a.merge(peer,left_on=K+["selected"],right_on=K+["method"],validate="many_to_one")
    assert len(paired)==len(a) and np.allclose(paired.log_loss_x,paired.log_loss_y)
    ref = pd.read_csv(D.parents[1]/"rq1/external_validation.csv")
    cols = ARM+["method"]
    r = ref[ref.target.isin(SPEC["domains"]) & ref.experiment_id.eq("RQ1-E01")].pivot(
        index=cols,columns="metric",values="estimate")
    observed = m[m.method.isin(["M0","Target-trained"])].groupby(cols)[METRICS]
    assert observed.nunique().eq(1).all().all() and len(r)==16
    np.testing.assert_allclose(observed.mean().loc[r.index],r[METRICS],rtol=0,atol=1e-9)


def tables(m):
    cols = CELL+["method"]
    m.loc[~m.method.isin(["M0","M1","M2","M3","Adaptive","Oracle",*ZERO]),"regret"] = np.nan
    m["agreement"] = (m.regret <= EPS).where(m.regret.notna()).astype(float)
    m["fallback"] = m.status.eq("fallback")
    m["unavailable"] = m.status.eq("unavailable")
    g = m.groupby(cols)
    summary = g[METRICS+["regret","agreement","fallback","unavailable"]].mean()
    summary["valid"] = g.log_loss.count()
    for col in ["regret","log_loss"]:
        for q in [10,25,50,75,90,95,100]:
            summary[f"{col}_p{q}"] = g[col].quantile(q/100)
    summary["regret_iqr"] = summary.regret_p75-summary.regret_p25
    summary.to_csv(D/"summary.csv")
    counts = m.groupby(cols+["effective","status","reason"],dropna=False).size().rename("count").reset_index()
    counts["rate"] = counts["count"]/100
    counts.to_csv(D/"availability.csv",index=False)
    m[m.method=="Adaptive"].groupby(CELL+["effective"]).size().div(100).rename("rate").to_csv(D/"selection.csv")
    z = pd.read_csv(D/"zero.csv")
    r = z[(z.comparison=="level") & z.metric.isin(["abs_log_oe","abs_intercept"])].copy()
    r = r.merge(r[r.method=="M0"][ARM+["metric","estimate"]],on=ARM+["metric"],suffixes=("","_M0"))
    r["reduction"] = r.estimate_M0-r.estimate
    r["recovery"] = r.reduction/r.estimate_M0.where(r.estimate_M0>1e-6)
    r.to_csv(D/"recovery.csv",index=False)
    return summary.reset_index()


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check(config, expected):
    fields = dict(config)
    stored = fields.pop("pipeline_hash",None)
    if not expected or stored != expected or canonical(fields) != expected:
        raise ValueError("Pipeline integrity failure")


def verify():
    config = json.loads(LOCK.read_text(encoding="utf8"))
    check(config,(D/"pipeline_v1.sha256").read_text().strip())
    if config["inputs"] != signature() or config["finalizer"] != digest(Path(__file__)):
        raise ValueError("Code, protocol or input changed")
    if platform.python_version() != config["python"] or any(
            version(k) != v for k,v in config["versions"].items()):
        raise ValueError("Runtime differs from the frozen pipeline")
    for name,sha in config["evidence"].items():
        if digest(D/name) != sha:
            raise ValueError(name)
    return config


def freeze(choice):
    def read(name):
        return yaml.safe_load((ROOT/name).read_text(encoding="utf8"))
    p = read("protocol_phase2.yaml")
    rules = p["closed_testing"]
    for name in ["min_clusters","grid_for_future_d1","alpha_simulation_only"]:
        rules.pop(name)
    rules.update(read("protocol_phase2_1.yaml")["closed_testing"])
    p["zero_label"]["n0_default"] = choice["method"]
    config = dict(version="pipeline-v1",frozen_utc=timestamp(),alpha=float(choice["alpha"]),
                  binding="Use the frozen alpha and zero_default. No retuning or test-time prevalence input.",
                  zero_default=choice["method"],zero_failure="M0",primary="log_loss",
                  protocol_hash=digest(ROOT/"protocol_d1.yaml"),inputs=signature(),
                  finalizer=digest(Path(__file__)),development=SPEC,updates=p["updates"],
                  closed_testing=rules,diagnosis=p["diagnosis"],zero_label=p["zero_label"],
                  models=BASE["models"],preprocessing=BASE["preprocessing"],features=BASE["features"],
                  seed=42,python=platform.python_version(),
                  versions={k:version(k) for k in ["numpy","scipy","scikit-learn","pandas","xgboost","pyarrow"]},
                  evidence={f.name:digest(f) for f in sorted(D.iterdir()) if f.suffix in [".csv",".parquet"]})
    config["pipeline_hash"] = canonical(config)
    save_json(LOCK,config)
    (D/"pipeline_v1.sha256").write_text(config["pipeline_hash"]+"\n")


def main():
    if not __debug__:
        raise RuntimeError("Checks required")
    if not LOCK.exists() and not (D/"pipeline_v1.sha256").exists():
        s,a,m = read_batches()
        validate(s,a,m)
        choice,m = select(a,m)
        adaptive = m[m.method=="Adaptive"]
        assert len(adaptive) == 5600 and not adaptive.duplicated(K).any()
        assert np.isfinite(adaptive.regret).all()
        positive = m[m.n_labels>0]
        group = positive.groupby("method")
        aggregate = group[METRICS+["regret"]].mean()
        aggregate["valid"] = group.log_loss.count()
        aggregate["fallback_rate"] = group.status.apply(lambda x:x.eq("fallback").mean())
        aggregate["unavailable_rate"] = group.status.apply(lambda x:x.eq("unavailable").mean())
        aggregate.to_csv(D/"positive_budgets.csv")
        summary = tables(m)
        for k,t in [("samples",s),("decisions",a),("metrics",m)]:
            t.to_parquet(D/(k+".parquet"),compression="zstd",index=False)
        from .d1_plots import plot, curves
        curves()
        plot(summary)
        freeze(choice)
    c = verify()
    print(c["alpha"],c["zero_default"],c["pipeline_hash"])


if __name__=="__main__":
    main()
