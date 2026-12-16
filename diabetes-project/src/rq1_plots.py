"""RQ1 figures from aggregate study tables. No fitting or participant-level data."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


TARGETS = ("White NH", "Black NH", "Hispanic", "Other", "IFLS5")
MODELS = ("LR spline", "XGBoost")
VARIANTS = {
    "no_race": "Bỏ sắc tộc",
    "no_activity": "Bỏ vận động",
    "no_heart": "Bỏ bệnh tim",
    "no_smoking": "Bỏ hút thuốc",
    "core4": "Giữ 4 biến",
}
INK, MUTED = "#192F46", "#43596B"
STYLES = (("#155890", "o"), ("#B44812", "s"))
ABSOLUTE = {
    "auroc": ("AUROC", None),
    "o_e": ("O/E", 1),
    "calibration_intercept": ("Intercept (log-odds)", 0),
    "calibration_slope": ("Slope", 1),
}
DIFFERENCES = {
    "auroc": ("Δ AUROC", 0),
    "abs_log_oe": ("Δ |log(O/E)|", 0),
    "abs_intercept": ("Δ |Intercept|", 0),
    "abs_slope_error": ("Δ |Slope − 1|", 0),
}
CI_NOTE = ("Khoảng tin cậy 95% từ 1.000 lần bootstrap theo người (NHANES) "
           "hoặc hộ (IFLS5). Không áp dụng trọng số khảo sát.")


def _canvas(width, height, title, subtitle, handles, note):
    """Reserve separate physical bands for headers, legend and footnotes."""
    fig = Figure(figsize=(width, height))
    left = .27 / width
    fig.text(left, 1 - .16 / height, title, va="top", weight="bold", fontsize=15)
    fig.text(left, 1 - .49 / height, subtitle, va="top", fontsize=10, color=MUTED)
    fig.legend(handles=handles, ncols=len(handles), loc="upper left",
               bbox_to_anchor=(left, 1 - .80 / height), frameon=False,
               borderaxespad=0, borderpad=0, columnspacing=2, fontsize=9.5)
    fig.text(left, .12 / height, note, va="bottom", fontsize=8.5, color=MUTED)
    return fig


def _save(fig, directory, name):
    for ext in ("png", "pdf"):
        metadata = {"Creator": "NHANES–IFLS5 / RQ1"}
        if ext == "pdf":
            metadata["CreationDate"] = None  # Avoid timestamp-only differences on replay.
        fig.savefig(directory / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=.14, metadata=metadata)
    fig.clear()


def _forest(directory, name, title, subtitle, frames, labels, metrics,
            *, by_model=False, sensitivity=False):
    """Two series per row. Ranges are drawn directly, including asymmetric CIs."""
    handles = [Line2D([], [], color=color, marker=marker, lw=1.5, ms=5, label=label)
               for label, (color, marker) in zip(labels, STYLES, strict=True)]
    groups = list(VARIANTS) if sensitivity else ([None] if by_model else MODELS)
    rows = [(target, group) for target in TARGETS for group in groups]
    y = np.arange(len(rows))
    width = {1: 10.6, 3: 12.4, 4: 13.4}[len(metrics)]
    height = 2.4 + len(rows) * (.48 if sensitivity else .78 if by_model else .54)
    fig = _canvas(width, height, title, subtitle, handles, CI_NOTE)
    axes = fig.subplots(1, len(metrics), sharey=True, squeeze=False)[0]
    fig.subplots_adjust(left=(1.35 if by_model else 2.38) / width, right=.974,
                        top=1 - 1.5 / height, bottom=.69 / height, wspace=.18)
    index = ["target", "method" if sensitivity else "model", "metric"]
    if by_model:
        index = ["target", "metric"]
    indexed = [f.set_index(index) for f in frames]
    if any(not table.index.is_unique for table in indexed):
        raise ValueError(f"Duplicate records for {name}")
    for ax, (metric, (axis_name, ideal)) in zip(axes, metrics.items(), strict=True):
        ax.set_title(axis_name, weight="bold", pad=9, fontsize=10.5)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.set_yticks(y, [target if by_model else VARIANTS.get(g, g) for target, g in rows])
        ax.tick_params(axis="y", length=0, pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6 if len(metrics) == 1 else 4))
        ax.grid(axis="x", color="#D5DFE8", lw=.6, zorder=0)
        for i, target in enumerate(TARGETS):
            start = i * len(groups) - .5
            if i % 2 == 0:
                ax.axhspan(start, start + len(groups), color="#F1F5F9", zorder=-2)
            if not by_model and ax is axes[0]:
                ax.text(-1.23 / ax.get_position().width / width, start + len(groups) / 2,
                        target, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=9.5, weight="bold")
        if ideal is not None:
            ax.axvline(ideal, color=MUTED, ls="--", lw=1.1, zorder=1)
        keys = [(target, metric) if by_model else (target, g, metric) for target, g in rows]
        for offset, table, (color, marker) in zip((-.16, .16), indexed, STYLES, strict=True):
            values = table.loc[keys, ["estimate", "ci_low", "ci_high"]].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f"Missing point or interval for {metric} in {name}")
            point, lower, upper = values.T
            ax.hlines(y + offset, lower, upper, lw=1.55, color=color, zorder=2)
            ax.scatter(point, y + offset, color=color, marker=marker, s=26, zorder=3,
                       edgecolors="white", linewidth=.5)
        ax.margins(x=.08)
    _save(fig, directory, name)


def _curves(directory, table, *, calibration):
    methods = ("M0", "Target-trained")
    labels = ("M0 · học trên toàn bộ nguồn", "Học tại đích")
    handles = [
        Line2D([], [], label=label, color=color, lw=1.8, ls=ls,
               marker=marker if calibration else "", ms=4)
        for label, (color, marker), ls in zip(labels, STYLES, ("-", "--"), strict=True)
    ]
    handles.append(Line2D([], [], lw=1, ls=":", color=MUTED,
                          label="Hiệu chỉnh lý tưởng" if calibration else "Phân loại ngẫu nhiên"))
    name = "calibration_curves" if calibration else "roc_curves"
    title = "Đường hiệu chỉnh" if calibration else "Đường ROC"
    xlabel = "Xác suất dự đoán trung bình" if calibration else "Tỷ lệ dương tính giả"
    ylabel = "Tỷ lệ dương tính quan sát" if calibration else "Độ nhạy"
    note = ("Mỗi điểm biểu diễn một nhóm phân vị xác suất dự đoán. "
            if calibration else "Mỗi đường biểu diễn các ngưỡng phân loại trên cùng tập kiểm tra. ")
    fig = _canvas(14.2, 7.65, f"{title} trên từng quần thể đích",
                  "RQ1 · NHANES theo từng nhóm sắc tộc và IFLS5 tại Indonesia",
                  handles, note + "Đường mô tả, không áp dụng trọng số khảo sát.")
    axes = fig.subplots(2, 5, sharex=True, sharey=True)
    fig.subplots_adjust(left=.067, right=.982, bottom=.135, top=.80, wspace=.13, hspace=.14)
    for row, model in enumerate(MODELS):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            if not row:
                ax.set_title(target, fontsize=10.5, weight="bold", pad=8)
            if not col:
                ax.set_ylabel(model, fontsize=10.5, weight="bold", labelpad=8)
            ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.1)
            for method, (color, marker), ls in zip(methods, STYLES, ("-", "--"), strict=True):
                data = table.loc[(table.target == target) & (table.model == model)
                                 & (table.method == method)]
                if calibration:
                    data = data[data.n > 0].sort_values("mean_probability")
                if data.empty:
                    raise ValueError(f"Missing {name} for {target}, {model}, {method}")
                if calibration:
                    ax.plot(data.mean_probability, data.positive_rate, marker=marker, ms=4,
                            color=color, ls=ls, lw=1.6, markeredgecolor="white", markeredgewidth=.4)
                else:
                    # Keep original ROC order, including vertical jumps at tied FPR.
                    ax.plot(data.fpr, data.tpr, color=color, ls=ls, lw=1.6)
            ticks = np.linspace(0, 1, 5)
            ax.set(xticks=ticks, yticks=ticks, xlim=(-.02, 1.02), ylim=(-.02, 1.02),
                   aspect="equal")
            ax.grid(color="#DCE4ED", lw=.55)
    fig.supxlabel(xlabel, y=.052, fontsize=10)
    fig.supylabel(ylabel, x=.004, fontsize=10, y=.47)
    _save(fig, directory, name)


def draw_figures(output: Path):
    """Render seven PNG/PDF pairs from the complete_study/rq1 export."""
    tables = Path(output) / "rq1"
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    internal = pd.read_csv(tables / "internal_validation.csv")
    external = pd.read_csv(tables / "external_validation.csv")
    same_fit = [internal[internal.method == "Source-dev"], external[external.method == "Source-dev"]]
    settings = {"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.axisbelow": True,
                "axes.spines.top": False, "axes.spines.right": False,
                "axes.spines.left": False, "axes.edgecolor": "#BDCAD6",
                "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42}
    with mpl.rc_context(settings):
        for name, title, metrics in [
            ("auroc_forest", "Khả năng phân biệt trên hai tập kiểm tra", ["auroc"]),
            ("calibration_forest", "Độ hiệu chỉnh trên hai tập kiểm tra",
             ["o_e", "calibration_intercept", "calibration_slope"]),
        ]:
            _forest(directory, name, title,
                    "RQ1 · Cùng mô hình học trên 75% nguồn NHANES, đánh giá trên phần nguồn giữ lại và tại đích.",
                    same_fit, ["Tập kiểm tra nguồn", "Tập kiểm tra đích"],
                    {metric: ABSOLUTE[metric] for metric in metrics})

        for stem, title, subtitle in [
            ("degradation", "Thay đổi khi chuyển mô hình từ nguồn sang đích",
             "Đích trừ nguồn, cùng mô hình học trên 75% nguồn NHANES. Bootstrap độc lập."),
            ("reference_gap", "Chênh lệch giữa mô hình học tại đích và M0",
             "Học tại đích trừ M0 học trên toàn bộ nguồn NHANES. Bootstrap ghép cặp trên cùng tập kiểm tra đích."),
            ("sensitivity_gap", "Độ nhạy khi thay đổi bộ biến dự báo",
             "Bộ rút gọn trừ M0 trên cùng tập kiểm tra đích. Bộ 4 biến gồm tuổi, giới, BMI và đột quỵ."),
        ]:
            table = pd.read_csv(tables / f"{stem}.csv")
            sensitivity = stem == "sensitivity_gap"
            _forest(directory, "sensitivity_forest" if sensitivity else stem + "_forest",
                    title, "RQ1 · " + subtitle,
                    [table[table.model == model] for model in MODELS], MODELS,
                    DIFFERENCES, by_model=not sensitivity, sensitivity=sensitivity)

        _curves(directory, pd.read_csv(tables / "roc.csv"), calibration=False)
        _curves(directory, pd.read_csv(tables / "calibration.csv"), calibration=True)
