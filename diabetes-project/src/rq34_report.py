"""Phase 5 figures and integrity checks."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .rq34 import (R3,R4,MANIFEST,B,ROOT,OUT,MODELS,verify_report,digest,save_json,
                   PIN,timestamp,example)

TARGETS = ["White NH","Black NH","Hispanic","Other","IFLS5"]
COLORS = ["#49627f","#007d74","#c8711f","#914b83","#b62e41"]


def save(fig,path,title,note):
    handles = {}
    for ax in fig.axes:
        h,l = ax.get_legend_handles_labels()
        handles.update(zip(l,h))
        ax.grid(alpha=.2)
    fig.suptitle(title,fontsize=15)
    fig.legend(handles.values(),handles.keys(),loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,.035))
    fig.text(.5,.014,note,ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.105,1,.965))
    for ext in [".pdf",".png"]:
        fig.savefig(path.with_suffix(ext),dpi=300)
    plt.close(fig)


def figures():
    t = pd.read_csv(R3/"success.csv")
    for criterion,file,title in [("joint","figure3","Joint calibration success"),
                                 ("discrimination","gain","AUROC gain ≥ 0.01")]:
        fig,axes = plt.subplots(2,2,figsize=(12,8),sharey=True)
        for i,stage in enumerate(["D1","D2"]):
            for j,model in enumerate(MODELS):
                ax = axes[i,j]
                ax.set_title(("NHANES" if not i else "IFLS5")+" · "+model)
                ax.axhline(80,ls="--",color="#888888",label="80%")
                for k,target in enumerate(TARGETS):
                    g = t[(t.stage==stage)&(t.target==target)&(t.model==model)&(t.criterion==criterion)]
                    if g.empty:
                        continue
                    x = np.arange(7)
                    ax.plot(x,g.success,marker="o",ms=4,color=COLORS[k],label=target)
                    if i:
                        ax.fill_between(x,100*g.low.values,100*g.high.values,color=COLORS[k],alpha=.16)
                    if g.success.max()>=80:
                        a = np.flatnonzero(g.success>=80)[0]
                        ax.scatter(a,g.success.iloc[a],marker="*",s=165,color=COLORS[k],edgecolor="black",zorder=4)
                ax.set_xticks(range(7),B)
                ax.set(xlabel="Released labels (n)",ylabel="Successful draws (%)",ylim=(-5,106))
        save(fig,R3/file,title+"   /   D1 and D2",
             "Stars mark first qualifying budgets. IFLS5 shading shows conditional Wilson 95% intervals. Zero labels are deterministic.")
    z = pd.read_csv(R4/"metrics.csv")
    z = z[z.comparison=="level"]
    bins = pd.read_csv(R4/"bins.csv")
    for metric in ["calibration","o_e","log_loss"]:
        fig,axes = plt.subplots(2,5,figsize=(16,7),sharex=True,sharey=True)
        for i,model in enumerate(MODELS):
            for j,target in enumerate(TARGETS):
                ax = axes[i,j]
                ax.set_title(f"{target} · {model}",fontsize=10)
                if metric=="calibration":
                    ax.plot([0,1],[0,1],":",color="grey",label="Ideal")
                    ax.set(xlabel="Predicted probability",ylabel="Observed proportion")
                else:
                    t = z[(z.target==target)&(z.model==model)&(z.metric==metric)]
                    p = t[t.method.str.startswith("U0-pi")]
                    x = p.method.str.split("-").str[-1].astype(float)
                    ax.errorbar(x,p.estimate,yerr=[p.estimate-p.ci_low,p.ci_high-p.estimate],
                                color=COLORS[3],marker="o",capsize=2,label="Simulated prior")
                    ax.set(xlabel="Train prevalence multiplier",ylabel="O/E" if metric=="o_e" else "Log loss")
                    if metric=="o_e":
                        ax.axhline(1,color="grey",ls=":",label="Ideal")
                for k,m in enumerate(["M0","U0-EM","U0-IW","U0-pi-1.0"]):
                    if metric=="calibration":
                        g = bins[(bins.target==target)&(bins.model==model)&(bins.method==m)]
                        if len(g):
                            ax.plot(g.mean_probability,g.positive_rate,"o-",ms=3,color=COLORS[k],
                                    label=m if k<3 else "Simulated prior ×1")
                    elif k<3 and m in t.method.values:
                        ax.axhline(t[t.method==m].estimate.item(),color=COLORS[k],label=m)
        save(fig,R4/metric,"NHANES and IFLS5   /   "+{"calibration":"Calibration by test decile",
             "o_e":"Prevalence sensitivity · O/E","log_loss":"Prevalence sensitivity · log loss"}[metric],
             "Only available methods shown. The simulated prior uses aggregate train labels." if metric=="calibration"
             else "95% conditional intervals from 1,000 paired resamples of NHANES individuals or IFLS5 households. Flat lines do not use the prior.")


def files():
    paths = [Path(__file__).resolve(),ROOT/"src/rq34.py",OUT/"rq1/internal_validation.csv"]
    paths.extend(f for d in (R3,R4) for f in d.iterdir() if f.is_file() and f!=MANIFEST)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}


def verify():
    verify_report()
    m = json.loads(MANIFEST.read_text())
    if m["pipeline_hash"]!=PIN or m["files"]!=files():
        raise ValueError("Phase 5 integrity failure")
    return m


if __name__=="__main__":
    verify_report()
    figures()
    save_json(MANIFEST,dict(files=files(),pipeline_hash=PIN,utc=timestamp(),riley_check=example(),
                           seed=42,paired_repetition_draws=10000,household_draws=1000))
    print(verify()["pipeline_hash"])
