"""Read D2 checkpoints without refitting. Aggregate paired test uncertainty."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .d2 import D, MODELS, PIN, OUT, guard, validate_files, digest, save_json, timestamp
from .d1 import METRICS, LEVELS, ZERO

K = ["model","n_labels","repetition"]
C = K[:2]
RELEASE = D/"report.json"


def verify_report():
    c,key = guard()
    r = json.loads(RELEASE.read_text())
    if (r["pipeline_hash"]!=PIN or r["reporter"]!=digest(Path(__file__))
            or key!=json.loads((D/"campaign.json").read_text())):
        raise ValueError("D2 release changed")
    validate_files(r["files"])
    return r


def validate(c,s,a,m):
    grid = pd.MultiIndex.from_product([MODELS,c["development"]["budgets"],range(100)],names=K)
    for t in [s,a,m[m.method=="Adaptive"]]:
        assert t.set_index(K).index.sort_values().equals(grid.sort_values())
    assert s.groupby(K[1:]).sample_hash.nunique().eq(1).all()
    assert s.n_labels.eq(s.n_positive+s.n_negative).all()
    assert a.units.eq(s.households).all() and a.alpha.eq(c["alpha"]).all()
    assert s[s.n_labels==0].released_rate.isna().all()
    assert len(m)==13000 and not m.duplicated(K+["method"]).any()
    assert m.groupby(K).size().reindex(grid).eq(np.where(grid.get_level_values(1)==0,11,9)).all()
    replay = a.full.copy()
    for i in reversed(range(3)):
        col = f"step{i}_p_value"
        if col in a:
            stop = a[col]>=c["alpha"]
            replay.loc[stop] = a.loc[stop,f"step{i}_null"]
    replay.loc[a.fallback.fillna("").ne("")] = "M0"
    replay.loc[a.n_labels==0] = c["zero_default"]
    assert replay.eq(a.selected).all()
    adaptive = m[m.method=="Adaptive"].set_index(K)
    assert adaptive.effective.eq(a.set_index(K).selected).all()
    assert np.isfinite(adaptive.regret).all() and m.regret.dropna().ge(-1e-12).all()
    ref = pd.read_csv(OUT/"rq1/external_validation.csv")
    ref = ref[(ref.target=="IFLS5") & (ref.experiment_id=="RQ1-E01")]
    cols = ["model","method"]
    expected = ref.pivot(index=cols,columns="metric",values="estimate")
    v = m[m.method.isin(["M0","Target-trained"])].groupby(cols)[METRICS]
    assert len(expected)==4 and v.nunique().eq(1).all().all()
    np.testing.assert_allclose(v.mean().loc[expected.index],expected[METRICS],rtol=0,atol=1e-9)


def paired(m,b):
    rows = []
    def record(method,comparison,name,values):
        valid = np.isfinite(values[:,0])
        if not valid.any():
            return
        mean = values[valid].mean(axis=0)
        assert np.isfinite(mean).all()
        lo,hi = np.quantile(mean[1:],[.025,.975])
        rows.append(dict(model=model,n_labels=n,method=method,comparison=comparison,
                         metric=name,estimate=mean[0],ci_low=lo,ci_high=hi,
                         draws=int(valid.sum()),boot_valid=len(mean)-1))
    for (model,n),t in m.groupby(C):
        # Every row of an array uses the same household resample at column j.
        idx = {k:g.sort_values("repetition").index.to_numpy() for k,g in t.groupby("method")}
        peers = LEVELS if n else ZERO
        oracle = np.nanmin([b[idx[k],0,:] for k in peers],axis=0)
        np.testing.assert_allclose(oracle[:,0],t.loc[idx["Oracle"],"log_loss"])
        np.testing.assert_allclose(b[idx["Adaptive"],0,0]-oracle[:,0],
                                   t.loc[idx["Adaptive"],"regret"],atol=1e-10)
        for k,ii in idx.items():
            if k=="Oracle":
                continue
            for j,name in enumerate(["log_loss","brier"]):
                data = b[ii,j,:]
                record(k,"level",name,data)
                if k!="Adaptive":
                    record(k,"Adaptive_minus_method",name,b[idx["Adaptive"],j,:]-data)
            if k in peers or k=="Adaptive":
                record(k,"level","regret",b[ii,0,:]-oracle)
    return pd.DataFrame(rows)


def tables(m):
    m["agreement"] = m.regret.le(1e-12).where(m.regret.notna()).astype(float)
    m["fallback"] = m.status.eq("fallback")
    m["unavailable"] = m.status.eq("unavailable")
    g = m.groupby(C+["method"])
    r = g[METRICS+["regret","agreement","fallback","unavailable"]].mean()
    r["valid"] = g.log_loss.count()
    for k in METRICS+["regret"]:
        for q in ([10,25,50,75,90,95,100] if k=="regret" else [10,90]):
            r[f"{k}_p{q}"] = g[k].quantile(q/100)
    r["regret_iqr"] = r.regret_p75-r.regret_p25
    r.to_csv(D/"summary.csv")
    m.groupby(C+["method","effective","status","reason"],dropna=False).size().div(100).rename("rate").to_csv(D/"availability.csv")
    sel = m[m.method=="Adaptive"].groupby(C+["effective"]).size().unstack(fill_value=0)
    sel = sel.reindex(columns=LEVELS,fill_value=0)
    assert sel.sum(axis=1).eq(100).all()
    sel.to_csv(D/"selection.csv")
    return r.reset_index(),sel


def plots(r,sel,ci):
    colors = ["#63758b","#008579","#dc8428","#905596","#162a44","#c14740"]
    for name,ylabel in [("log_loss","Log loss"),("regret","Excess log loss"),
                        ("selection","Selection (%)"),("paired","Log loss difference")]:
        fig,axes = plt.subplots(1,2,figsize=(11,4.7),sharey=True)
        for ax,model in zip(axes,MODELS):
            ticks = sel.loc[model].index
            x = np.arange(len(ticks))
            ax.set_title(model)
            ax.set_xticks(x,ticks)
            ax.set_xlabel("Released labels (n)")
            ax.grid(axis="y",alpha=.2)
            ax.set_axisbelow(True)
            if name=="selection":
                base = np.zeros(len(x))
                for i,k in enumerate(LEVELS):
                    y = sel.loc[model,k].to_numpy()
                    ax.bar(x,y,bottom=base,color=colors[i],label=k)
                    base += y
            elif name=="paired":
                t = ci[(ci.model==model)&(ci.metric=="log_loss")&(ci.comparison=="Adaptive_minus_method")]
                ax.axhline(0,color="#444444",ls=":")
                for i,k in enumerate(["M0","M1","Pooled"]):
                    g = t[t.method==k].sort_values("n_labels")
                    ax.errorbar(x+(i-1)*.16,g.estimate,yerr=[g.estimate-g.ci_low,g.ci_high-g.estimate],
                                label="Adaptive − "+k,fmt="o",color=colors[i],capsize=3)
            else:
                for i,k in enumerate([*LEVELS,"Adaptive","Oracle"]):
                    if k=="Oracle" and name=="regret":
                        continue
                    g = r[(r.model==model)&(r.method==k)].sort_values("n_labels")
                    ax.plot(x,g[name],label=k,color=colors[i],lw=2.6 if k=="Adaptive" else 1.3,
                            ls="--" if k=="Oracle" else "-")
                    if k=="Adaptive":
                        ax.fill_between(x,g[name+"_p10"].to_numpy(),g[name+"_p90"].to_numpy(),color=colors[i],alpha=.13)
        axes[0].set_ylabel(ylabel)
        fig.suptitle("IFLS5   /   D2     •     "+ylabel+" by label budget",fontsize=15)
        fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=6,frameon=False,bbox_to_anchor=(.5,.04))
        caption = {"paired":"95% conditional paired intervals from 1,000 household resamples. Negative favors Adaptive.",
                   "selection":"100 draws per budget on a fixed test cohort. The zero-label decision is deterministic."}
        fig.text(.5,.015,caption.get(name,"Means over 100 draws. Shading shows adaptive P10–P90 across label draws on the same test cohort."),ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.13,1,.96))
        for ext in ["pdf","png"]:
            fig.savefig(D/f"{name}.{ext}",dpi=300)
        plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    if RELEASE.exists():
        print(verify_report()["pipeline_hash"])
        return
    c,key = guard()
    assert key==json.loads((D/"campaign.json").read_text())
    complete = json.loads((D/"complete.json").read_text())
    assert complete["pipeline_hash"]==PIN
    validate_files(complete["files"])
    stems = [f"{i}_{j}_" for i in range(2) for j in range(0,100,10)]
    def read(k):
        return pd.concat([pd.read_parquet(D/"batches"/(p+k+".parquet")) for p in stems],ignore_index=True)
    s,a,m = map(read,["samples","decisions","metrics"])
    validate(c,s,a,m)
    boot = np.concatenate([np.load(D/"batches"/(p+"paired.npy")) for p in stems])
    ci = paired(m,boot)
    ci.to_csv(D/"paired_ci.csv",index=False)
    r,sel = tables(m)
    for k,t in [("samples",s),("decisions",a),("metrics",m)]:
        t.to_parquet(D/(k+".parquet"),index=False,compression="zstd")
    plots(r,sel,ci)
    files = {p.name:digest(p) for p in sorted(D.iterdir()) if p.is_file()}
    save_json(RELEASE,dict(utc=timestamp(),files=files,pipeline_hash=PIN,reporter=digest(Path(__file__))))
    print(verify_report()["pipeline_hash"])


if __name__=="__main__":
    main()
