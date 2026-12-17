"""NHANES development figures. No external-domain input."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .d1 import D, MODELS, SPEC, domains, setup, metric
from .utils import get_calibration_bins

B = SPEC["budgets"]
T = SPEC["domains"]
COLORS = ["#546881","#008579","#dd8629","#91579d","#182747","#bb4843"]


def panels():
    fig,axes = plt.subplots(2,4,figsize=(14,7),sharex=True,sharey=True)
    for i,model in enumerate(MODELS):
        for j,target in enumerate(T):
            ax = axes[i,j]
            ax.set_title(f"{target} · {model}",fontsize=10)
            ax.grid(axis="y",alpha=.22)
            ax.set_axisbelow(True)
    return fig,axes


def finish(fig,name,title,x,y,note=""):
    fig.suptitle("NHANES 2015–2018   /   D1     •     "+title,fontsize=15)
    fig.supxlabel(x,y=.12,fontsize=11)
    fig.supylabel(y,fontsize=11)
    h = {}
    for ax in fig.axes:
        handles,labels = ax.get_legend_handles_labels()
        h.update(zip(labels,handles))
    if h:
        fig.legend(h.values(),h.keys(),loc="lower center",ncol=len(h),frameon=False,
                   bbox_to_anchor=(.5,.045))
    fig.text(.5,.016,note,ha="center",fontsize=9)
    fig.tight_layout(rect=(.01,.14,1,.96))
    for ext in ["png","pdf"]:
        fig.savefig(D/f"{name}.{ext}",dpi=300)
    plt.close(fig)


def curves():
    # Rebuild aggregate bins only. Check the replay against the zero-label table.
    rows = []
    z = pd.read_csv(D/"zero.csv")
    ref = z[(z.metric=="log_loss") & (z.comparison=="level")]
    for d in domains():
        for model in MODELS:
            cache = setup(d,model)
            for method,p in cache[6].items():
                y = cache[2]
                saved = ref[(ref.target==d.name)&(ref.model==model)&(ref.method==method)]
                assert abs(metric(y,p)["log_loss"]-saved.estimate.item()) < 1e-10
                rows.append(get_calibration_bins(y,p).assign(target=d.name,model=model,method=method))
    pd.concat(rows).to_csv(D/"zero_bins.csv",index=False)


def plot(summary):
    sel = pd.read_csv(D/"selection.csv")
    for name,axis in [("log_loss","Log loss"),("regret","Excess log loss"),("selection","Selection (%)")]:
        fig,axes = panels()
        for i,model in enumerate(MODELS):
            for j,target in enumerate(T):
                ax = axes[i,j]
                x = np.arange(len(B))
                ax.set_xticks(x,B,fontsize=8)
                if name=="selection":
                    sub = sel[(sel.target==target)&(sel.model==model)]
                    base = np.zeros(len(B))
                    for k,m in enumerate(["M0","M1","M2","M3","U0-EM","U0-IW"]):
                        r = sub[sub.effective==m].set_index("n_labels").rate.reindex(B,fill_value=0)*100
                        if r.sum():
                            ax.bar(x,r,bottom=base,label=m,color=COLORS[k])
                        base += r.to_numpy()
                    assert np.allclose(base,100)
                    continue
                sub = summary[(summary.target==target)&(summary.model==model)]
                for k,m in enumerate(["M0","M1","M2","M3","Adaptive","Oracle"]):
                    if m=="Oracle" and name=="regret":
                        continue
                    r = sub[sub.method==m].set_index("n_labels").loc[B]
                    main = m=="Adaptive"
                    ax.plot(x,r[name],label=m,color=COLORS[k],lw=2.3 if main else 1.3,
                            ls="--" if m=="Oracle" else "-",marker="o" if main else None,ms=4)
                    if main:
                        ax.fill_between(x,r[name+"_p10"].to_numpy(),r[name+"_p90"].to_numpy(),
                                        color=COLORS[k],alpha=.12)
        finish(fig,name,axis+" by label budget","Released target labels (n)",axis,
               "100 draws per cell. Fixed test sets. Zero labels give a deterministic decision." if name=="selection"
               else "Means over 100 draws. Shading shows adaptive P10–P90 on fixed tests. Fixed methods include fallback.")
    shift = pd.read_csv(D/"shift.csv")
    fig,ax = plt.subplots(figsize=(10,6))
    data = shift[(shift.metric=="js") & ~shift.variable.isin(["probability","logit"])].pivot_table(
        index="variable",columns="target",values="value")[T]
    img = ax.imshow(np.sqrt(data),cmap="Blues",aspect="auto",vmin=0,vmax=1)
    ax.set_xticks(range(4),T)
    ax.set_yticks(range(len(data)),data.index)
    for i,j in np.ndindex(data.shape):
        v = data.iloc[i,j]
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.3 else "black")
    fig.colorbar(img,ax=ax,label="√JS")
    finish(fig,"shift","Source vs target train · Jensen–Shannon divergence","Held-out group","Input",
           "Cells show JS (bits), color uses √JS. Race defines the split. Both families use the same inputs.")
    z = pd.read_csv(D/"zero.csv")
    bins = pd.read_csv(D/"zero_bins.csv")
    for name in ["calibration","sensitivity"]:
        fig,axes = panels()
        for i,model in enumerate(MODELS):
            for j,target in enumerate(T):
                ax = axes[i,j]
                methods = ["M0","U0-EM","U0-IW-no-race"]
                if name=="calibration":
                    ax.plot([0,1],[0,1],"k:",label="Ideal")
                    for k,m in enumerate(methods+["U0-pi-1.0"]):
                        rows = bins[(bins.target==target)&(bins.model==model)&(bins.method==m)]
                        if len(rows):
                            ax.plot(rows.mean_probability,rows.positive_rate,"o-",ms=3,color=COLORS[k],
                                    label=m if k!=3 else "Oracle train prior")
                else:
                    rows = z[(z.target==target)&(z.model==model)&(z.metric=="o_e")&(z.comparison=="level")]
                    ax.axhline(1,color="black",ls=":",label="Ideal")
                    for k,m in enumerate(methods):
                        if m in rows.method.values:
                            ax.axhline(rows[rows.method==m].estimate.item(),color=COLORS[k],label=m)
                    p = rows[rows.method.str.startswith("U0-pi")]
                    ax.errorbar(p.method.str.split("-").str[-1].astype(float),p.estimate,
                                yerr=[p.estimate-p.ci_low,p.ci_high-p.estimate],color=COLORS[3],
                                label="Oracle train prior",fmt="o-",capsize=3)
        if name=="calibration":
            finish(fig,name,"Zero-label calibration","Predicted probability","Observed proportion",
                   "Test deciles. Reduced IW and train prevalence are sensitivity analyses only.")
        else:
            finish(fig,name,"Simulated prevalence error","Multiplier of target train prevalence","Observed / expected",
                   "95% conditional percentile intervals from 1,000 individual test resamples for simulated priors.")
