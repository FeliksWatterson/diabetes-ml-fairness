"""Phase 2: synthetic methods validation only. No study data are loaded."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from dataclasses import asdict
import hashlib
import json
from importlib.metadata import version
import platform
import time

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
import yaml

from .rq1 import ROOT, OUT, PROTOCOL, fit, digest, save_json, timestamp
from .study_data import FEATURES, LABEL
from .rq1_metrics import METRICS, evaluate
from .model_updating import Scores, LEVELS, fit_updates, frozen_scores
from .shift_diagnosis import diagnose
from .update_evaluation import label_indices, sample_summary
from .zero_label import fit_pi, fit_em, fit_iw, source_calibration, PREVALENCE_FACTORS

SPEC = ROOT / "protocol_phase2.yaml"
AMENDMENT = ROOT / "protocol_phase2_1.yaml"
OUTPUT = OUT / "phase2"
MODULES = ("phase2_validation", "model_updating", "shift_diagnosis", "zero_label", "update_evaluation",
           "rq1", "rq1_metrics", "study_data", "utils", "phase2_plots")


def synthetic_population(size, prior, rng):
    """A known-prior binary mixture. All X|Y rules are identical across domains."""
    y = rng.binomial(1, prior, size)
    X = pd.DataFrame({
        "age": np.clip(np.rint(rng.normal(43 + 13*y, 13)), 18, 80),
        "sex": rng.integers(1, 3, size),
        "race_ethnicity": rng.choice(["A", "B", "C", "D"], size),
        "bmi": np.clip(rng.normal(24 + 3*y, 4.5), 14, 48),
        "smoking_status": rng.choice(["never", "former", "current"], size),
        "physical_activity": rng.binomial(1, .52 - .11*y),
        "heart_attack": rng.binomial(1, .08 + .08*y),
        "stroke": rng.binomial(1, .06 + .07*y)})
    X.loc[rng.random(size) < .08, "physical_activity"] = np.nan
    X.loc[rng.random(size) < .02, "bmi"] = np.nan
    return X, y


def row_metrics(y, p):
    values = evaluate(y, p, np.ones((1, len(y))))[0]
    return dict(zip(METRICS, values, strict=True))


def decision_log(path, alpha):
    decision = path.select(alpha)
    info = dict(full=LEVELS[path.design.full], design_reason=path.design.reason,
                units=path.design.units, revision_rank=path.design.dimension,
                selected=decision.selected, fallback=decision.reason, tested=len(decision.tests))
    for level, item in path.candidates.items():
        info[f"{level}_status"] = item.reason or "ok"
        info[f"{level}_ll"] = item.ll
        info[f"{level}_test_ll"] = path.inference_candidates[level].ll
        info[f"{level}_test_status"] = path.inference_candidates[level].reason or "ok"
    m2 = path.candidates["M2"]
    info["slope_nonpositive"] = bool(m2.beta[1] <= 0) if m2.available else None
    for i, test in enumerate(decision.tests):
        for key, value in asdict(test).items():
            info[f"step{i}_{key}"] = value
    return info


def simulate_one(sim, design, n, truth, rep):
    seed = [sim["seed"], sim["designs"].index(design), n, LEVELS.index(truth), rep]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    z = rng.normal(-1, 1, n)
    extra = rng.normal(size=(n, 3))
    scores = Scores(expit(z), extra, ("u", "v", "w"))
    eta = {"M0": z, "M1": z + 1.25, "M2": .1 + .3*z, "M3": z + 1.5*extra[:, 0]}[truth]
    groups = None
    noise = rng.normal(size=n)
    if design == "household_pairs":
        groups = np.arange(n)//2
        rho = sim["within_pair_latent_correlation"]
        noise = np.sqrt(rho)*rng.normal(size=(n+1)//2)[groups] + np.sqrt(1-rho)*noise
    y = (ndtr(noise) < expit(eta)).astype(int)
    path = fit_updates(scores, y, groups=groups)
    info = decision_log(path, sim["alpha"])
    return dict(design=design, n=n, truth=truth, repetition=rep, seed="-".join(map(str, seed)),
                n_positive=int(y.sum()), correct=info["selected"] == truth,
                over_update=info["selected"] > truth, **info)


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z = 1.959963984540054
    p, a = k/n, z*z/n
    center = (p+a/2)/(1+a)
    half = z*np.sqrt((p*(1-p)+a/4)/n)/(1+a)
    return max(0.,center-half), min(1.,center+half)


def summarize(frame):
    rows = []
    for keys, group in frame.groupby(["design", "truth", "n"], sort=False):
        design, truth, n = keys
        valid = group.fallback.fillna("").eq("") & group.tested.gt(0)
        tested = group.loc[valid]
        low, high = wilson(group.over_update.sum(), len(group))
        is_null = truth == "M0"
        conditional = tested.over_update.mean() if len(tested) else np.nan
        rows.append(dict(design=design, n=n, truth=truth, repetitions=len(group),
                         full=group.full.iat[0], n_valid=len(tested), fallback_rate=1-valid.mean(),
                         correct_rate=group.correct.mean(), over_update=group.over_update.mean(),
                         ci_low=low, ci_high=high, conditional_over_update=conditional,
                         review=bool(is_null and (not len(tested) or conditional > .075)),
                         **{m: group.selected.eq(m).mean() for m in LEVELS}))
    return pd.DataFrame(rows)


def integrated_checks(config, spec, bases=None):
    """Train both actual source pipelines on synthetic data, evaluate on independent draws."""
    rng = np.random.default_rng(spec["simulation"]["seed"] + 1)
    Xs, ys = synthetic_population(4800, .22, rng)
    Xv, yv = synthetic_population(1800, .22, rng)
    Xt, yt = synthetic_population(1800, .12, rng)
    Xe, ye = synthetic_population(3000, .12, rng)
    groups = np.arange(len(Xt))//2
    shift, zero, decisions, fixed = [], [], [], []
    for model in config["models"]:
        pipeline = fit(config, model, Xs.assign(**{LABEL: ys}), FEATURES)
        base = frozen_scores(pipeline, Xs)
        train = frozen_scores(pipeline, Xt)
        if bases is not None:
            bases[model] = train.subset(slice(800))
        test = frozen_scores(pipeline, Xe)
        held = frozen_scores(pipeline, Xv)
        source = source_calibration(yv, held.p)
        shift.append(diagnose(Xs, Xt, base.p, train.p, source_y=ys, target_groups=groups).assign(model=model))
        # No target outcomes enter zero-label fitting. The generating parameter is known.
        methods = [fit_pi(train.p, .12, provenance="external", factor=f) for f in PREVALENCE_FACTORS]
        methods.extend([fit_em(train.p, float(ys.mean())),
                        fit_iw(Xs, ys, Xt, config, model, target_groups=groups)])
        unsupported = Xt.assign(race_ethnicity="unseen")
        methods.extend([fit_iw(Xs, ys, unsupported, config, model, target_groups=groups),
                        fit_iw(Xs, ys, unsupported, config, model, target_groups=groups, exclude_race=True)])
        zero.append(dict(model=model, method="M0", scenario="label_shift", status="ok",
                         **row_metrics(ye, test.p), **{"source_" + k: v for k, v in source.items()}))
        for i, method in enumerate(methods):
            no_support = i >= 7
            evaluation = Xe.assign(race_ethnicity="unseen") if no_support else Xe
            metrics = {}
            if method.status == "ok":
                prediction = method.predict(evaluation if method.pipeline is not None else test.p)
                metrics = row_metrics(ye, prediction)
            zero.append(dict(model=model, method=method.method, status=method.status,
                             scenario="unseen_race" if no_support else "label_shift",
                             reason=method.reason, offset=method.offset, **method.diagnostics, **metrics))
        for n in spec["sampling"]["budgets"]:
            idx = label_indices(len(Xt), n, 0, 0)
            y = yt[idx]
            for design, codes in [("iid", None), ("household_pairs", groups[idx])]:
                path = fit_updates(train.subset(idx), y, groups=codes)
                details = decision_log(path, spec["simulation"]["alpha"])
                decisions.append(dict(model=model, design=design, **sample_summary(idx, y, codes),
                                      **details, kept_names="|".join(path.design.kept_names)))
                for method in LEVELS:
                    effective, reason = path.resolve(method)
                    prediction = path.predict(test, effective)
                    fixed.append(dict(model=model, design=design, n_labels=n, requested=method,
                                      effective=effective, reason=reason, **row_metrics(ye, prediction)))
    return {"shift": pd.concat(shift, ignore_index=True), "zero_label": pd.DataFrame(zero),
            "integration_decisions": pd.DataFrame(decisions), "integration_predictions": pd.DataFrame(fixed)}


def family_null(sim, scores, model, design, rep):
    seed = [sim["seed"], 100, int(model == "XGBoost"), int(design != "iid"), rep]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    noise = rng.normal(size=800)
    groups = None
    if design != "iid":
        groups = np.r_[np.arange(400)//2, np.arange(200,600)]
        rho = sim["within_pair_latent_correlation"]
        noise = np.sqrt(rho)*rng.normal(size=600)[groups] + np.sqrt(1-rho)*noise
    y = (ndtr(noise) < scores.p).astype(int)
    info = decision_log(fit_updates(scores, y, groups=groups), sim["alpha"])
    return dict(design=design, model=model, n=800, truth="M0", repetition=rep,
                seed="-".join(map(str, seed)), n_positive=int(y.sum()),
                correct=info["selected"] == "M0", over_update=info["selected"] != "M0", **info)


def identity():
    files = [PROTOCOL, SPEC, AMENDMENT, *[ROOT / "src" / f"{m}.py" for m in MODULES]]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    versions = {pkg: version(pkg) for pkg in ["numpy","scipy","pandas","scikit-learn","xgboost","matplotlib","pyarrow","PyYAML"]}
    versions["python"] = platform.python_version()
    body = dict(hashes=hashes, versions=versions)
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(), body


def run(smoke=False):
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    amendment = yaml.safe_load(AMENDMENT.read_text(encoding="utf-8"))
    if digest(SPEC) != amendment["parent_sha256"] or amendment["closed_testing"]["representative_seed"] != 42:
        raise ValueError("Inconsistent amendment")
    spec["simulation"]["seed"] = amendment["simulation"]["seed"]
    config = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if digest(PROTOCOL) != spec["parent_sha256"] or spec["phase"] != 2 or not spec["no_phase3"]:
        raise ValueError("Unexpected protocol")
    key, meta = identity()
    base = OUTPUT / ("smoke" if smoke else "validation") / key[:16]
    base.mkdir(parents=True, exist_ok=True)
    sim = spec["simulation"]
    start = time.perf_counter()
    def note(text):
        line = f"{timestamp()} {text}"
        print(line, flush=True)
        with (base / "run.log").open("a", encoding="utf-8") as file:
            print(line, file=file)
    note(f"synthetic only, smoke={smoke}, id={key}")
    if not smoke:
        marker = OUTPUT / "smoke" / key[:16] / "manifest.json"
        if not marker.exists():
            raise ValueError("Run --smoke for this exact code and protocol first")
        validation = json.loads(marker.read_text())
        if (validation["identity"] != key or not validation["smoke"] or
                any(digest(marker.parent / name) != sha for name, sha in validation["artifacts"].items())):
            raise ValueError("Inconsistent smoke results")
    bases = {}
    for name, table in integrated_checks(config, spec, bases).items():
        table.to_csv(base / f"{name}.csv", index=False)
    note("Integrated synthetic checks complete")
    def batch(name, truth, func, *args):
        repetitions = 4 if smoke else sim["null_repetitions" if truth == "M0" else "alternative_repetitions"]
        path = base / f"{name}.parquet"
        marker = path.with_suffix(".json")
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["sha256"] != digest(path) or saved["identity"] != key:
                raise ValueError(f"Invalid checkpoint: {path.name}")
            frame = pd.read_parquet(path)
            action = "reused"
        else:
            frame = pd.DataFrame([func(sim, *args, r) for r in range(repetitions)])
            frame.to_parquet(path, index=False, compression="zstd")
            save_json(marker, dict(identity=key, sha256=digest(path), repetitions=repetitions))
            action = "created"
        if len(frame) != repetitions or frame.repetition.tolist() != list(range(repetitions)):
            raise RuntimeError("Incomplete simulation")
        note(f"{action} {path.name} n_reps={repetitions}")
        return frame

    frames = []
    for design in sim["designs"]:
        for truth in LEVELS:
            for n in sim["null_n"] if truth == "M0" else [sim["alternative_n"]]:
                frames.append(batch(f"{design}_{truth}_{n}", truth, simulate_one, design, n, truth))
    all_rows = pd.concat(frames, ignore_index=True)
    summary = summarize(all_rows)
    summary.to_csv(base / "simulation_summary.csv", index=False)
    by_family = []
    total = len(all_rows)
    for model, scores in bases.items():
        rows = pd.concat([batch(f"{model.replace(' ', '_')}_{design}", "M0", family_null, scores, model, design)
                          for design in ("iid", "mixed_households")], ignore_index=True)
        by_family.append(summarize(rows).assign(model=model, revision_rank=int(rows.revision_rank.iat[0])))
        total += len(rows)
    pd.concat(by_family, ignore_index=True).to_csv(base / "family_null.csv", index=False)
    if not smoke:
        from .phase2_plots import draw
        draw(base)
    if identity()[0] != key:
        raise ValueError("Code changed while running")
    artifacts = {p.name:digest(p) for p in base.iterdir() if p.name not in {"manifest.json","run.log"}}
    save_json(base / "manifest.json", dict(identity=key, **meta, smoke=smoke, synthetic_only=True,
              total_repetitions=total, seconds=time.perf_counter()-start, utc=timestamp(), artifacts=artifacts))
    save_json(OUTPUT / ("smoke.json" if smoke else "checkpoint.json"),
              dict(relative_path=base.relative_to(OUTPUT).as_posix(), identity=key,
                   manifest_sha256=digest(base / "manifest.json")))
    note(f"Complete: {total} synthetic repetitions")
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
