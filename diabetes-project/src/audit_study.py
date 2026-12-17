"""Read-only checks of frozen study inputs and results. Write only to audit/."""
import ast
import json
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .rq34_report import verify as verify_phase5
from .verify_rq1 import verify as verify_rq1
from .verify_phase2 import verify_checkpoint
from .d1 import (BASE, ROOT, OUT, F, Y, MODELS, ZERO, LEVELS, digest, save_json,
                 timestamp, label_indices, sample_summary, METRICS)
from .d1_finalize import D as D1, tune, verify as verify_lock
from .d2 import D as D2, PIN, validate_files
from .study_data import load_cohorts,split_domains
from .rq34 import R3,R4,first

A = OUT/"audit"
K = ["target","model","n_labels","repetition"]


def inventory():
    rows = []
    for p in sorted((ROOT/"notebooks").glob("*.ipynb")):
        if p.stat().st_size==0 and p.name[:2] in {"10","11","12"}:
            rows.append(dict(notebook=p.name,role="empty placeholder",sha256=digest(p)))
            continue
        nb = nbformat.read(p,4)
        code = [c for c in nb.cells if c.cell_type=="code"]
        errors = sum(o.output_type=="error" for c in code for o in c.outputs)
        rows.append(dict(notebook=p.name,code=len(code),unexecuted=sum(c.execution_count is None for c in code),
                         errors=errors,outputs=sum(len(c.outputs) for c in code),
                         role="study" if p.name.startswith("15_") else "baseline" if p.name.startswith("14_") else "legacy",
                         sha256=digest(p)))
        if p.name.startswith("15_"):
            nbformat.validate(nb)
            assert not errors and [c.execution_count for c in code]==list(range(1,len(code)+1))
            for i,c in enumerate(nb.cells):
                if c.cell_type=="code":
                    assert nb.cells[i-1].cell_type=="markdown" and "RQ" in nb.cells[i-1].source
                    assert c.outputs
    pd.DataFrame(rows).to_csv(A/"notebooks.csv",index=False)
    code = sorted([*ROOT.glob("src/*.py"),*ROOT.glob("tests/*.py")])
    for path in code:
        ast.parse(path.read_text(encoding="utf-8-sig"))
    return {p.relative_to(ROOT).as_posix():digest(p) for p in code}


def samples():
    nh,ifls,_ = load_cohorts(ROOT,BASE)
    assert F==BASE["features"] and Y not in F and len(set(F))==8
    draws = pd.concat([pd.read_parquet(p/"samples.parquet") for p in [D1,D2]])
    assert len(draws)==7000 and not draws.duplicated(K).any()
    ref = pd.read_csv(OUT/"manifests/splits.csv").set_index(["target","role"])
    audit = []
    for i,d in enumerate(split_domains(nh,ifls,BASE)):
        d.validate()
        for r in d.manifest():
            old = ref.loc[d.name,r["role"]]
            assert old.ordered_index_sha256==r["ordered_index_sha256"] and old.positive==r["positive"]
        tr = d.target_train
        labels = tr[Y].to_numpy(int)
        h = tr.index.get_level_values("hhid14").to_numpy() if i==4 else None
        g = draws[draws.target==d.name]
        for row in g.itertuples():
            pos = label_indices(len(tr),row.n_labels,i,row.repetition)
            s = sample_summary(pos,labels[pos],h[pos] if i==4 else None)
            assert row.sample_hash==s["sample_hash"] and row.n_positive==s["n_positive"]
            assert row.n_negative==s["n_negative"] and row.seed==f"42-{i}-{row.repetition}"
            assert i!=4 or row.households==s["households"]
            assert np.isnan(row.released_rate) if not len(pos) else row.released_rate==labels[pos].mean()
        assert g.groupby(["n_labels","repetition"]).sample_hash.nunique().eq(1).all()
        audit.append(dict(target=d.name,source=len(d.source),train=len(tr),test=len(d.target_test),
                          overlap_people=len(tr.index.intersection(d.target_test.index)),
                          overlap_households=len(set(h)&set(d.target_test.index.get_level_values("hhid14"))) if i==4 else None,
                          verified_draws=len(g)))
    pd.DataFrame(audit).to_csv(A/"splits.csv",index=False)


def decisions(path,c):
    a = pd.read_parquet(path/"decisions.parquet")
    m = pd.read_parquet(path/"metrics.parquet")
    assert not m.duplicated(K+["method"]).any()
    if path==D1:
        assert len(a)==24000 and len(m)==52000
        assert tune(a,"alpha",c["development"]["alpha"])[0]==c["alpha"]
        zero = m[m.n_labels.eq(0)&m.method.isin(ZERO)]
        assert tune(zero,"method",ZERO)[0]==c["zero_default"]
    else:
        assert len(a)==1400 and len(m)==13000 and a.alpha.eq(c["alpha"]).all()
    predicted = a.full.copy()
    for j in [2,1,0]:
        stop = a[f"step{j}_p_value"]>=a.alpha
        predicted.loc[stop] = a.loc[stop,f"step{j}_null"]
    predicted.loc[a.fallback.fillna("").ne("")] = "M0"
    predicted.loc[a.n_labels.eq(0)] = c["zero_default"]
    assert predicted.eq(a.selected).all()
    sel = m[m.method=="Adaptive"].set_index(K).sort_index()
    chosen = a[a.alpha==c["alpha"]].set_index(K).selected
    assert sel.effective.reindex(chosen.index).eq(chosen).all()
    assert sel[sel.index.get_level_values(2)==0].effective.eq(c["zero_default"]).all()
    peer = m[(m.n_labels.gt(0)&m.method.isin(LEVELS))|(m.n_labels.eq(0)&m.method.isin(ZERO))]
    best = peer.groupby(K).log_loss.min()
    np.testing.assert_allclose(best,m[m.method=="Oracle"].set_index(K).log_loss.sort_index())
    np.testing.assert_allclose(sel.log_loss-best,sel.regret,atol=1e-12)
    effective = peer.set_index(K+["method"])
    keys = pd.MultiIndex.from_frame(sel.reset_index()[K+["effective"]])
    np.testing.assert_allclose(sel[METRICS],effective.reindex(keys)[METRICS])
    summary = pd.read_csv(path/"summary.csv")
    if path==D2:
        summary["target"]="IFLS5"
    summary = summary.set_index(K[:-1]+["method"])
    np.testing.assert_allclose(m.groupby(K[:-1]+["method"])[METRICS].mean().sort_index(),
                               summary[METRICS].sort_index(),atol=1e-12)


def synthesis():
    d = pd.read_csv(D2/"summary.csv")
    ci = pd.read_csv(D2/"paired_ci.csv")
    ci = ci[(ci.comparison=="Adaptive_minus_method")&(ci.method=="M0")&(ci.metric=="log_loss")]
    out = d[d.method=="Adaptive"].merge(ci[["model","n_labels","estimate","ci_low","ci_high"]],
                                       on=["model","n_labels"],validate="1:1")
    np.testing.assert_allclose(out.log_loss-out.estimate,out.model.map(d[d.method=="M0"].groupby("model").log_loss.mean()))
    draws = pd.read_parquet(R3/"draws.parquet")
    t = draws[draws.stage=="D2"].copy()
    t["joint_check"] = (t.status=="ok")&t.o_e.between(.9,1.1)&t.calibration_slope.between(.8,1.2)
    assert t.joint_check.eq(t.joint).all()
    rates = t.groupby(["model","n_labels"])[["joint","discrimination"]].mean()
    for model in MODELS:
        for k in rates:
            assert first(rates.loc[model,k]) is None
    cols = ["model","n_labels","log_loss","estimate","ci_low","ci_high","regret","agreement","fallback","o_e","calibration_slope","auroc"]
    out = out[cols].merge(rates.reset_index(),on=["model","n_labels"]).rename(columns={"estimate":"delta_vs_M0"})
    out.to_csv(A/"ifls.csv",index=False)
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    colors = ["#235589","#ae451a"]
    for i,model in enumerate(MODELS):
        g = out[out.model==model].sort_values("n_labels")
        x = np.arange(7)
        for ax,col,scale in zip(axes.flat,["delta_vs_M0","regret","joint","fallback"],[1,1,100,100]):
            xx = x+(i-.5)*.16
            if col=="delta_vs_M0":
                ax.errorbar(xx,g[col],yerr=[g[col]-g.ci_low,g.ci_high-g[col]],color=colors[i],
                            fmt="o",capsize=3,label=model)
            else:
                ax.plot(x,g[col]*scale,color=colors[i],marker=["o","s"][i],label=model,ms=5)
            ax.set_xticks(x,g.n_labels)
    for ax,title in zip(axes.flat,["A   Adaptive − M0 · log loss","B   Mean log loss above oracle",
                                    "C   Joint calibration success (%)","D   Fallback to M0 (%)"]):
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.grid(axis="y",alpha=.25)
        ax.set_xlabel("Released labels (n)")
    axes[0,0].axhline(0,ls=":",color="black")
    axes[1,0].axhline(80,ls="--",color="grey")
    for ax in axes[1]:
        ax.set_ylim(-4,103)
    fig.suptitle("IFLS5   /   Updating performance by label budget",fontsize=16)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.04))
    fig.text(.5,.02,"100 draws per budget on one test set. A: paired 95% intervals from 1,000 household resamples. C: 80% target.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.1,1,.96))
    for ext in ["png","pdf"]:
        fig.savefig(A/f"ifls.{ext}",dpi=300)
    plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    A.mkdir(exist_ok=True)
    c = verify_lock()
    assert c["pipeline_hash"]==PIN
    verify_phase5()
    r1 = verify_rq1(OUT)
    sim = verify_checkpoint()
    # Check local cache if present. A clean checkout only has archived aggregates.
    local = (D2/"batches").is_dir()
    if local:
        validate_files(json.loads((D2/"complete.json").read_text())["files"])
    samples()
    for d in [D1,D2]:
        decisions(d,c)
    synthesis()
    figures = []
    for d in [OUT/"figures",OUT/"phase2/validation"/sim["identity"][:16],D1,D2,R3,R4,A]:
        for p in sorted(d.glob("*.png")):
            with Image.open(p) as im:
                assert min(im.info["dpi"])>=299.9
                im.verify()
            assert p.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
            figures.append(dict(path=p.relative_to(OUT).as_posix(),png=digest(p),pdf=digest(p.with_suffix(".pdf"))))
    pd.DataFrame(figures).to_csv(A/"figures.csv",index=False)
    source = inventory()
    files = {p.name:digest(p) for p in A.glob("*.csv")}
    save_json(A/"verification.json",dict(utc=timestamp(),pipeline_hash=PIN,rq1=r1,phase2=sim,
              draws=7000,decision_rows=25400,figures=len(figures),source=source,tables=files,d2_cache=local,
              protocols={p.name:digest(p) for p in ROOT.glob("protocol*.yaml")}))
    print("Audit OK",len(figures),"figure pairs",len(source),"Python files")


if __name__=="__main__":
    main()
