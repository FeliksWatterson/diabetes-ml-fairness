"""Gán nhãn đái tháo đường cho NHANES 2011-2018 và IFLS5.

Cài:  pip install pandas
Chạy: python gan_nhan_dtd.py --nhanes data/nhanes --ifls data/ifls5
"""
import argparse
from pathlib import Path

import pandas as pd

CUT = 6.5                                   # % HbA1c, thang máu toàn phần
CYCLES = {"G": "2011-2012", "H": "2013-2014", "I": "2015-2016", "J": "2017-2018"}
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
        4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}

# ĐỐI CHIẾU CODEBOOK IFLS5 TRƯỚC KHI CHẠY. A1C_COL = None thì script in danh sách cột rồi dừng.
IFLS = {"DBS_FILE": "dbs_ifls5_public_use.dta", "A1C_COL": None, "A1C_IS_RAW_DBS": False,
        "CD_FILE": "b3b_cd3.dta", "CD_DIABETES": "B",       # cdtype của đái tháo đường
        "AGE_FILE": "ptrack.dta", "AGE_COL": "age_14", "ID": "pidlink"}


def label_diabetes(a1c, dx, cut=CUT):
    """dx: 1 = đã chẩn đoán, 0 = chưa, NaN = không rõ. Trả về 1 / 0 / NA (NA = loại)."""
    y = pd.Series(pd.NA, index=a1c.index, dtype="Int64")
    y[(a1c < cut) & dx.eq(0)] = 0
    y[(a1c >= cut) | (a1c.notna() & dx.eq(1))] = 1
    return y


def load_nhanes(folder):
    def read(name):
        path = next(p for p in folder.iterdir() if p.name.lower() == f"{name}.xpt".lower())
        return pd.read_sas(path, format="xport")

    frames = []
    for s, cycle in CYCLES.items():
        demo = read(f"DEMO_{s}")[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG",
                                  "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]]
        d = (demo.merge(read(f"GHB_{s}")[["SEQN", "LBXGH"]], on="SEQN", how="left")
                 .merge(read(f"DIQ_{s}")[["SEQN", "DIQ010"]], on="SEQN", how="left"))
        frames.append(d.assign(cycle=cycle))
    d = pd.concat(frames, ignore_index=True)
    d = d[(d.RIDAGEYR >= 20) & d.RIDEXPRG.ne(1)].copy()
    d["a1c"] = d.LBXGH
    d["dx"] = d.DIQ010.map({1: 1, 2: 0, 3: 0})      # 3 = borderline; 7, 9 thành NaN
    d["race"] = d.RIDRETH3.map(RACE)
    return d


def load_ifls(folder):
    c = IFLS
    dbs = pd.read_stata(folder / c["DBS_FILE"], convert_categoricals=False)
    if c["A1C_COL"] is None:
        raise SystemExit(f"Điền A1C_COL trong IFLS. Các cột hiện có: {list(dbs.columns)}")
    cd = pd.read_stata(folder / c["CD_FILE"], convert_categoricals=False)
    cd = cd[cd.cdtype.astype(str).str.strip().eq(c["CD_DIABETES"])]
    age = pd.read_stata(folder / c["AGE_FILE"], convert_categoricals=False)
    d = (dbs[[c["ID"], c["A1C_COL"]]]
         .merge(cd[[c["ID"], "cd05"]], on=c["ID"], how="left", validate="one_to_one")
         .merge(age[[c["ID"], c["AGE_COL"]]], on=c["ID"], how="left", validate="one_to_one"))
    d["a1c"] = d[c["A1C_COL"]]
    if c["A1C_IS_RAW_DBS"]:
        d["a1c"] = 1.348 * d["a1c"] - 5.516          # IFLS5 DBS User Guide, WR-1143/6
    d["dx"] = d.cd05.map({1: 1, 3: 0})               # 1 = có, 3 = không, còn lại NaN
    d = d[d[c["AGE_COL"]] >= 20].copy()
    share = (d.a1c.dropna() >= CUT).mean()
    if not 0.03 < share < 0.20:
        raise SystemExit(f"{share:.1%} có HbA1c >= 6.5% (kỳ vọng khoảng 9%). "
                         "Kiểm tra lại thang đo HbA1c và A1C_IS_RAW_DBS.")
    return d


def report(d, name):
    d["y"] = label_diabetes(d.a1c, d.dx)
    known, hi = d.dx.eq(1) & d.a1c.notna(), d.a1c >= CUT
    pos, neg = int(d.y.eq(1).sum()), int(d.y.eq(0).sum())
    print(f"\n=== {name} ===")
    for k, v in {"Người đủ điều kiện tuổi/thai kỳ": len(d), "Loại: thiếu HbA1c": d.a1c.isna().sum(),
                 "Loại: HbA1c < 6.5%, không rõ chẩn đoán": (d.y.isna() & d.a1c.notna()).sum(),
                 "Dương (y=1)": pos, "  đã chẩn đoán, HbA1c >= 6.5%": (known & hi).sum(),
                 "  đã chẩn đoán, HbA1c < 6.5%": (known & ~hi).sum(),
                 "  chưa/không rõ chẩn đoán, HbA1c >= 6.5%": (~known & hi).sum(),
                 "Âm (y=0)": neg}.items():
        print(f"{k:<45}{int(v):>8,}")
    print(f"{'Tỷ lệ dương':<45}{pos / (pos + neg):>8.1%}")
    if "race" in d:
        t = d.dropna(subset=["y"]).groupby("race").y.agg(n="size", duong="sum")
        print(t.assign(am=t.n - t.duong, ty_le=(100 * t.duong / t.n).astype(float).round(1)))
    return d.dropna(subset=["y"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhanes", type=Path)
    ap.add_argument("--ifls", type=Path)
    a = ap.parse_args()
    if a.nhanes:
        report(load_nhanes(a.nhanes), "NHANES 2011-2018").to_csv("nhanes_labeled.csv", index=False)
    if a.ifls:
        report(load_ifls(a.ifls), "IFLS5").to_csv("ifls5_labeled.csv", index=False)
