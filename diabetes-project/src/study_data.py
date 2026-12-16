"""Cohort construction and partitions. The IFLS rules are ported from notebook 14, cell 4."""
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

LABEL = "diabetes_label"
KEYS = ["hhid14", "pid14"]
FEATURES = ["age", "sex", "race_ethnicity", "bmi", "smoking_status", "physical_activity", "heart_attack", "stroke"]


def load_ifls(raw):

    def read_ifls(name, columns, extra_keys=()):
        path = raw / f"{name}.dta"
        keys = [*KEYS, *extra_keys]
        data = pd.read_stata(path, columns=[*keys, "pidlink", *columns], convert_categoricals=False)
        assert data[keys].notna().all().all()
        table = data.set_index(keys)
        assert table.index.is_unique
        return table

    base = read_ifls("b3b_cov", ["age", "sex"])
    base = base.loc[base.age.between(18, 120)].copy()
    assert base.pidlink.notna().all() and base.pidlink.ne("").all() and base.pidlink.is_unique

    def align(table):
        matched = table.reindex(base.index)
        known = matched.pidlink.notna() & matched.pidlink.ne("")
        assert known.sum() == base.index.isin(table.index).sum()
        assert (matched.loc[known, "pidlink"] == base.loc[known, "pidlink"]).all()
        return matched.drop(columns="pidlink")

    roster = align(read_ifls("bk_ar1", ["ar15d"]))
    body = align(read_ifls("bus_us", ["us04", "us04x", "us06", "us06x", "us18ac"]))
    tobacco = align(read_ifls("b3b_km", ["km01a", "km01d", "km01e", "km04"]))
    conditions = read_ifls("b3b_cd3", ["cd05"], ["cdtype"])
    activity = read_ifls("b3b_kk2", ["kk02m", "kk02n1", "kk02n2", "kk02o"], ["kktype"])
    dbs = align(read_ifls("dbs_ifls5_public_use", ["a1c_revx", "a1c_rev"]))

    def weekly_bounds(answers):
        duration = answers.kk02n2
        lower = duration.map({11: 10, 12: 30, 21: 120, 22: 240})
        upper = duration.map({11: 30, 12: 120, 21: 240, 22: 1441})
        consistent = ((duration.isin([11, 12]) & answers.kk02n1.eq(1))
                      | (duration.isin([21, 22]) & answers.kk02n1.eq(2)))
        valid = answers.kk02m.eq(1) & answers.kk02o.between(1, 7) & consistent
        no = answers.kk02m.eq(3)
        return (lower.mul(answers.kk02o).where(valid).mask(no, 0),
                upper.mul(answers.kk02o).where(valid).mask(no, 0))

    vig_low, vig_high = weekly_bounds(align(activity.xs("A", level="kktype")))
    mod_low, mod_high = weekly_bounds(align(activity.xs("B", level="kktype")))
    pa = pd.Series(pd.NA, index=base.index, dtype="Int64")
    # Cận trên của khoảng là mở; đúng 150 ở cận trên vẫn chưa đạt ngưỡng.
    upper = 2 * vig_high + mod_high
    pa.loc[upper.le(150)] = 0
    pa.loc[(2 * vig_low.fillna(0) + mod_low.fillna(0)).ge(150)] = 1

    smoked = tobacco.km01d.eq(1) | tobacco.km01e.eq(1)
    never = tobacco.km01a.eq(3) | (tobacco.km01a.eq(1) & tobacco.km01d.eq(3) & tobacco.km01e.eq(3))
    smoke = tobacco.km04.map({1: "current", 3: "former"}).where(smoked).mask(never, "never").astype("string")
    height = body.us04.where(body.us04x.eq(1) & body.us04.gt(0)) / 100
    weight = body.us06.where(body.us06x.eq(1) & body.us06.gt(0))
    ethnicity = pd.Series("Other", index=base.index, dtype="string").where(roster.ar15d.isin([*range(1,24),25,26,27,28,29,95]))

    def diagnosis(code):
        return align(conditions.xs(code, level="cdtype")).cd05.map({1: 1, 3: 0}).astype("Int64")

    ifls = pd.DataFrame({"age": base.age.clip(upper=80), "sex": base.sex.map({1: 1, 3: 2}).astype("Int64"),
                         "race_ethnicity": ethnicity, "bmi": weight / height.pow(2), "smoking_status": smoke,
                         "physical_activity": pa, "heart_attack": diagnosis("F"), "stroke": diagnosis("H")})
    valid_a1c = dbs.a1c_revx.eq(1) & dbs.a1c_rev.gt(0) & np.isfinite(dbs.a1c_rev)
    history = diagnosis("B")
    medication = body.us18ac.eq(1)
    positive = history.eq(1).fillna(False) | medication | dbs.a1c_rev.ge(6.5)
    negative = history.eq(0).fillna(False) & ~positive
    ifls[LABEL] = pd.Series(pd.NA, index=base.index, dtype="Int64")
    ifls.loc[valid_a1c & positive, LABEL] = 1
    ifls.loc[valid_a1c & negative, LABEL] = 0
    eligibility = pd.DataFrame({"adult_interviews": [len(ifls)], "valid_a1c": [int(valid_a1c.sum())],
                                "labeled": [int(ifls[LABEL].notna().sum())], "positive": [int(ifls[LABEL].sum())]})
    ifls = ifls.dropna(subset=[LABEL])
    assert ifls.index.is_unique and ifls.columns.tolist() == [*FEATURES, LABEL]
    assert not set(FEATURES) & {"a1c_rev", "us18ac", "cd05"}
    return ifls, eligibility


def load_cohorts(project, config):
    if not __debug__:
        raise RuntimeError("Run without -O to retain data integrity checks")
    assert config["features"] == FEATURES
    nhanes = pd.read_parquet(project / "data/processed/nhanes_2015_2018.parquet",
                             columns=["SEQN", *FEATURES, LABEL]).set_index("SEQN")
    assert nhanes.index.notna().all() and nhanes.index.is_unique
    assert nhanes[LABEL].value_counts().to_dict() == {0: 8558, 1: 2274}
    assert set(nhanes.race_ethnicity) == set(config["data"]["d1"])
    ifls, eligibility = load_ifls(project / "data/raw/ifls/2014-2015")
    assert set(ifls.race_ethnicity.dropna()) == {"Other"}
    for cohort in (nhanes, ifls):
        assert cohort.age.between(18, 80).all() and cohort.bmi.dropna().gt(0).all()
        assert cohort[LABEL].notna().all() and set(cohort[LABEL]) == {0, 1}
        assert cohort.sex.dropna().isin([1, 2]).all()
        assert cohort.smoking_status.dropna().isin(["never", "former", "current"]).all()
        for col in ["heart_attack", "stroke", "physical_activity"]:
            assert cohort[col].dropna().isin([0, 1]).all()
    return nhanes, ifls, eligibility


@dataclass
class Domain:
    name: str
    source: pd.DataFrame
    development: pd.DataFrame
    source_test: pd.DataFrame
    target_train: pd.DataFrame
    target_test: pd.DataFrame

    def validate(self):
        s, d, h, t, v = self.source, self.development, self.source_test, self.target_train, self.target_test
        for frame in (s, d, h, t, v):
            if not frame.index.is_unique or set(frame[LABEL]) != {0, 1}:
                raise ValueError("Duplicate ID or class missing")
        if len(d.index.intersection(h.index)) or not d.index.union(h.index).equals(s.index.sort_values()):
            raise ValueError("Source overlap or incomplete split")
        if len(t.index.intersection(v.index)):
            raise ValueError("Target overlap")
        if self.name == "IFLS5":
            if set(t.index.get_level_values("hhid14")) & set(v.index.get_level_values("hhid14")):
                raise ValueError("Household leakage")
        elif (len(s.index.intersection(t.index.union(v.index))) or s.race_ethnicity.eq(self.name).any()
              or not (t.race_ethnicity.eq(self.name).all() and v.race_ethnicity.eq(self.name).all())):
            raise ValueError("LOGO source contains target or target group is inconsistent")

    def manifest(self):
        for role in ["source", "development", "source_test", "target_train", "target_test"]:
            frame = getattr(self, role)
            index = frame.index
            digest = hashlib.sha256(pd.util.hash_pandas_object(index).values.tobytes()).hexdigest()
            households = index.get_level_values("hhid14").nunique() if "hhid14" in index.names else None
            yield dict(target=self.name, role=role, n=len(frame), positive=int(frame[LABEL].sum()),
                       households=households, ordered_index_sha256=digest)


def split_domains(nhanes, ifls, config):
    seed, rule = config["seed"], config["split"]

    def split(frame):
        return train_test_split(frame, test_size=rule["test_fraction"], stratify=frame[LABEL], random_state=seed)

    for name in [*config["data"]["d1"], config["data"]["d2"]]:
        if name == "IFLS5":
            source = nhanes
            folds = StratifiedGroupKFold(n_splits=rule["ifls_folds"], shuffle=True, random_state=seed)
            local, held = next(folds.split(ifls, ifls[LABEL].astype(int), groups=ifls.index.get_level_values("hhid14")))
            train, test = ifls.iloc[local], ifls.iloc[held]
            assert len(train) + len(test) == len(ifls)
        else:
            group = nhanes.race_ethnicity.eq(name)
            source = nhanes.loc[~group]
            train, test = split(nhanes.loc[group])
            assert len(source) + len(train) + len(test) == len(nhanes)
        domain = Domain(name, source, *split(source), train, test)
        domain.validate()
        yield domain
