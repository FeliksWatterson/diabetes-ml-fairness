"""Synthetic methods validation charts. No population estimates."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, MaxNLocator

NAVY, TEAL, ORANGE = "#183652", "#087E79", "#B6481A"


def finish(fig, base, stem, title, description, note):
    fig.text(.035, .96, title, fontsize=15, weight="bold", color=NAVY, va="top")
    fig.text(.035, .888, description, fontsize=10, color="#3F5060", va="top")
    fig.text(.035, .04, note, fontsize=9, color="#3F5060", va="bottom")
    for ax in fig.axes:
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    for ext in ("png", "pdf"):
        fig.savefig(base / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    fig.clear()


def draw(base):
    summary = pd.read_csv(base / "simulation_summary.csv")
    fig = Figure(figsize=(11.8,5.6))
    ax, bars = fig.subplots(1,2)
    fig.subplots_adjust(left=.085, right=.965, bottom=.22, top=.74, wspace=.28)
    for offset, (design, name, color) in enumerate([("iid","Độc lập",TEAL),("household_pairs","Theo hộ",ORANGE)]):
        sub = summary[(summary.truth == "M0") & (summary.design == design)].sort_values("n")
        idx = np.arange(len(sub)) + (offset-.5)*.15
        ok = sub.n_valid.values > 0
        ax.vlines(idx[ok], sub.ci_low[ok], sub.ci_high[ok], color=color, lw=2)
        ax.scatter(idx[ok], sub.over_update[ok], color=color, label=name, s=38, zorder=3)
        for pos in idx[~ok]:
            ax.text(pos, .006, "Dự phòng", fontsize=8, color=color, ha="left")
    ax.axhline(.05, ls="--", color=NAVY, label="α mô phỏng 5%")
    ax.set(xticks=range(3), xticklabels=["25","100","800"], xlim=(-.35,2.35), ylim=(0,.115),
           xlabel="Số người có nhãn",ylabel="Tỷ lệ chọn mức cao hơn M0")
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncols=3)
    ax.set_title("Khi M0 đúng", color=NAVY, pad=10, weight="bold")
    sub = summary.loc[summary.n.eq(800)].sort_values(["truth","design"], ascending=[True,False])
    pos, bottom = np.arange(8), np.zeros(8)
    for method, color in zip(["M0","M1","M2","M3"],[NAVY,TEAL,"#DC9631",ORANGE]):
        bars.bar(pos, sub[method], bottom=bottom, width=.83, color=color, label=method)
        bottom += sub[method].values
    bars.set(xticks=pos, xticklabels=["ĐL","Hộ"]*4, ylim=(0,1.16), ylabel="Tần suất lựa chọn")
    bars.yaxis.set_major_formatter(PercentFormatter(1,0))
    bars.set_title("Mức được chọn theo cơ chế sinh dữ liệu · n = 800", color=NAVY, pad=10, weight="bold", fontsize=11)
    bars.legend(ncols=4, frameon=False, fontsize=8.5, loc="upper center")
    for i in range(4):
        bars.text(i*2+.5,-.17,f"M{i} đúng",transform=bars.get_xaxis_transform(), ha="center",fontsize=9)
    finish(fig,base,"closed_testing","Kiểm định đóng trên dữ liệu mô phỏng",
           "RQ2-E03   /   Khoảng Wilson 95% cho tỷ lệ chọn cập nhật trong 1.000 lần M0 đúng. Mỗi cơ chế thay thế có 500 lần.",
           "ĐL = độc lập. Mỗi hộ có tối đa hai người. Kiểm định dùng một đại diện ngẫu nhiên mỗi hộ. Ước lượng sau chọn dùng đủ n nhãn.")

    zero = pd.read_csv(base / "zero_label.csv")
    shift = pd.read_csv(base / "shift.csv")
    fig = Figure(figsize=(11.8,5.6))
    ax, curve = fig.subplots(1,2)
    fig.subplots_adjust(left=.085,right=.975,bottom=.22,top=.76,wspace=.29)
    data = shift[(shift.model == "LR spline") & (shift.metric == "js") & ~shift.variable.isin(["probability","logit"])].sort_values("value")
    ax.barh(np.arange(len(data)), data.value, color=TEAL, label="Nguồn và đích")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set(yticks=np.arange(len(data)),yticklabels=[{"age":"Tuổi","sex":"Giới","race_ethnicity":"Sắc tộc",
           "bmi":"BMI","smoking_status":"Hút thuốc","physical_activity":"Vận động",
           "heart_attack":"Bệnh tim","stroke":"Đột quỵ"}[s] for s in data.variable], xlabel="Phân kỳ Jensen–Shannon (bit)")
    ax.set_title("Khác biệt phân bố từng biến", color=NAVY, pad=10, weight="bold")
    ax.legend(frameon=False, loc="lower right",fontsize=9)
    for model, color in [("LR spline",TEAL),("XGBoost",ORANGE)]:
        s = zero[(zero.model==model) & (zero.method=="U0-pi")].sort_values("factor")
        curve.plot((s.factor - 1)*100,s.o_e,"o-", color=color,label=model)
    curve.axhline(1, ls="--",color=NAVY,label="O/E lý tưởng")
    curve.set(xticks=[-20,-10,0,10,20],xlabel="Sai lệch tương đối của tỷ lệ đầu vào (%)",ylabel="O/E trên test giả lập")
    curve.legend(frameon=False, fontsize=9)
    curve.set_title("Neo xác suất theo tỷ lệ đã biết", color=NAVY, pad=10, weight="bold")
    finish(fig,base,"shift_zero","Chẩn đoán shift và kiểm tra U0-π trên dữ liệu mô phỏng",
           "RQ2-E01 và RQ4-E01   /   Tỷ lệ sinh nhãn dương ở nguồn là 22% và ở đích là 12%. Phân bố X theo từng lớp được giữ cố định.",
           "Một bộ dữ liệu giả lập. Trái dùng covariate train. Phải đánh giá trên 3.000 quan sát riêng, không dùng nhãn test để tính hệ số dịch.")
