"""Run with python -m src.rq1 from diabetes-project. Only RQ1 is implemented."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBClassifier

from .study_data import FEATURES, LABEL, load_cohorts, split_domains
from .rq1_metrics import METRICS, bootstrap_counts, evaluate, summarize
from .utils import build_preprocessor, get_calibration_bins

ROOT = Path(__file__).resolve().parents[1]
BRANCH = ROOT / "results/nhanes_to_ifls"
BASE = BRANCH / "external_validation/logo_ifls_8_features"
OUT = BRANCH / "complete_study"
PROTOCOL = ROOT / "protocol.yaml"
KEYS = ["target", "model", "method", "metric"]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def make_pipeline(config, model, features):
    if not set(features) <= set(FEATURES) or not {"age", "bmi"} <= set(features):
        raise ValueError("Unexpected predictors")
    prep = build_preprocessor()
    prep.transformers = [(name, step, [c for c in cols if c in features])
                         for name, step, cols in prep.transformers]
    params = config["models"][model]
    if model == "LR spline":
        prep.transformers[0][1].steps.append(("spline", SplineTransformer(**params["spline"])))
        clf = LogisticRegression(random_state=config["seed"], **params["logistic"])
    elif model == "XGBoost":
        clf = XGBClassifier(random_state=config["seed"], **params)
    else:
        raise ValueError(model)
    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def fit(config, model, frame, features):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipe = make_pipeline(config, model, features).fit(frame[features], frame[LABEL].astype(int))
    assert list(pipe.feature_names_in_) == features and list(pipe.classes_) == [0, 1]
    return pipe


def curves(frame, probability, tags):
    y = frame[LABEL].to_numpy(dtype=int)
    fpr, tpr, _ = roc_curve(y, probability)
    roc = pd.DataFrame(dict(fpr=fpr, tpr=tpr)).assign(**tags)
    cal = get_calibration_bins(y, probability, n_bins=10).assign(**tags)
    return roc, cal


def run_domain(domain, config, repetitions, minimum):
    """One fit per method, reuse the development model and paired resampling plans."""
    domain.validate()
    boot = config["bootstrap"]
    src, dst = domain.source_test, domain.target_test
    clusters = dst.index.get_level_values("hhid14") if domain.name == "IFLS5" else dst.index
    plan_src = bootstrap_counts(src.index, repetitions, boot["source_seed"])
    plan_dst = bootstrap_counts(clusters, repetitions, boot["target_seed"])
    results, samples, roc, calibration = [], [], [], []
    for model in config["models"]:
        def record(table, method, draws, experiment):
            tags = dict(target=domain.name, model=model, method=method, table=table, experiment_id=experiment)
            results.extend({**tags, **row} for row in summarize(draws, boot["confidence"], minimum))
            # No IDs or individual predictions in these checkpoint files.
            samples.append(pd.DataFrame(draws[1:], columns=METRICS).assign(
                **tags, repetition=np.arange(1, repetitions + 1)))

        def test(pipe, frame, plan):
            p = pipe.predict_proba(frame[list(pipe.feature_names_in_)])[:, 1].astype(float)
            return p, evaluate(frame[LABEL], p, plan, config["rq1"]["clip"])

        for method, train in [("M0", domain.source), ("Target-trained", domain.target_train)]:
            pipe = fit(config, model, train, FEATURES)
            p, draws = test(pipe, dst, plan_dst)
            record("external_validation", method, draws, "RQ1-E01")
            line, bins = curves(dst, p, dict(target=domain.name, model=model, method=method))
            roc.append(line)
            calibration.append(bins)
            if method == "M0":
                baseline = draws
            else:
                record("reference_gap", "Target-trained minus M0", draws - baseline, "RQ1-E04")

        dev = fit(config, model, domain.development, FEATURES)
        _, internal = test(dev, src, plan_src)
        _, transfer = test(dev, dst, plan_dst)
        record("internal_validation", "Source-dev", internal, "RQ1-E02")
        record("external_validation", "Source-dev", transfer, "RQ1-E02")
        record("degradation", "Source-dev", transfer - internal, "RQ1-E04")

        for method, drop in config["sensitivity_drop"].items():
            features = [name for name in FEATURES if name not in drop]
            _, draws = test(fit(config, model, domain.source, features), dst, plan_dst)
            record("sensitivity", method, draws, "RQ1-E04")
            record("sensitivity_gap", method, draws - baseline, "RQ1-E04")

    return {"metrics": pd.DataFrame(results), "bootstrap": pd.concat(samples, ignore_index=True),
            "roc": pd.concat(roc, ignore_index=True), "calibration": pd.concat(calibration, ignore_index=True)}


def checkpoint(domain, config, directory, identity):
    path = directory / domain.name.replace(" ", "_")
    path.mkdir(exist_ok=True)
    marker = path / "complete.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["identity"] != identity or any(digest(path / k) != v for k, v in saved["files"].items()):
            raise ValueError("Inconsistent checkpoint. Use a fresh run directory.")
        return "reused"
    started = time.perf_counter()
    tables = run_domain(domain, config, config["bootstrap"]["repetitions"], 950)
    hashes = {}
    for name, frame in tables.items():
        file = path / (name + ".parquet")
        frame.to_parquet(file, index=False, compression="zstd")
        pd.testing.assert_frame_equal(pd.read_parquet(file), frame, check_dtype=False)
        hashes[file.name] = digest(file)
    save_json(marker, dict(identity=identity, files=hashes, finished=timestamp(),
                           seconds=time.perf_counter() - started))
    return "created"


def reconcile(summary, config, folder):
    original = pd.read_csv(BASE / "metrics_bootstrap.csv")
    check = original.merge(summary, how="left", on=KEYS, suffixes=("_14", ""), validate="one_to_one")
    assert len(check) == 120
    tol = config["rq1"]["tolerance_vs_14"]
    check["match"] = check.boot_valid.eq(check.boot_valid_14)
    for field in ["estimate", "ci_low", "ci_high"]:
        check["delta_" + field] = check[field] - check[field + "_14"]
        check["match"] &= check["delta_" + field].abs() <= tol["estimate" if field == "estimate" else "ci"]
    check.to_csv(folder / "baseline_comparison.csv", index=False)
    if not check["match"].all():
        raise ValueError("Inspect baseline_comparison.csv before interpreting results")
    previous = pd.read_csv(BASE / "ifls_plot_metrics.csv").set_index(["model", "method"])
    for key, old in previous.iterrows():
        subset = summary[(summary.target == "IFLS5") & (summary.model == key[0]) & (summary.method == key[1])]
        for metric in ["auroc", "average_precision", "brier"]:
            np.testing.assert_allclose(subset.set_index("metric").loc[metric, "estimate"], old[metric], atol=1e-10, rtol=0)
    return check.filter(like="delta_").abs().max().to_dict()


def inventory(config):
    manifest = json.loads((BASE / "manifest.json").read_text())
    assert config["models"]["XGBoost"] == manifest["xgboost"]
    assert config["features"] == manifest["features"] and config["seed"] == manifest["seed"]
    assert config["bootstrap"]["repetitions"] == manifest["bootstrap_replicates"] == 1000
    assert METRICS == sum([config["rq1"][k] for k in ["primary", "additional", "deviations"]], [])
    inputs = {k: digest(ROOT / k) for k in manifest["source_sha256"]}
    if inputs != manifest["source_sha256"] or len(inputs) != 8:
        raise ValueError("Source data changed from notebook 14")
    libs = ["pandas", "numpy", "scipy", "scikit-learn", "xgboost", "pyarrow", "matplotlib", "PyYAML"]
    versions = {"python": platform.python_version(), **{lib: version(lib) for lib in libs}}
    code = {s: digest(ROOT / "src" / s) for s in ["rq1.py", "study_data.py", "rq1_metrics.py", "utils.py"]}
    return dict(protocol_sha256=digest(PROTOCOL), data_sha256=inputs, versions=versions, code_sha256=code,
                notebook14_sha256=digest(ROOT / "notebooks/14_ifls_transfer.ipynb"),
                baseline_sha256={file.name: digest(file) for file in BASE.iterdir() if file.is_file()})


def prepare(config, folder):
    nhanes, ifls, eligible = load_cohorts(ROOT, config)
    missing = pd.concat([pd.DataFrame(dict(feature=FEATURES, dataset=name, n=len(df),
                            n_missing=df[FEATURES].isna().sum().values))
                         for name, df in [("NHANES", nhanes), ("IFLS5", ifls)]], ignore_index=True)
    missing["fraction"] = missing.n_missing / missing.n
    domains = list(split_domains(nhanes, ifls, config))
    counts = pd.DataFrame([dict(target=d.name, n_source=len(d.source), n_target_train=len(d.target_train),
                                n_test=len(d.target_test), n_positive=int(d.target_test[LABEL].sum())) for d in domains])
    for filename, frame in [("split_counts", counts), ("ifls_eligibility", eligible),
                            ("ifls_missing", missing.loc[missing.dataset == "IFLS5", ["feature", "n_missing"]].reset_index(drop=True))]:
        pd.testing.assert_frame_equal(frame, pd.read_csv(BASE / f"{filename}.csv"), check_dtype=False)
    eligible.to_csv(folder / "ifls_eligibility.csv", index=False)
    missing.to_csv(folder / "missing.csv", index=False)
    counts.to_csv(folder / "split_counts.csv", index=False)
    return domains


def run(output=OUT):
    output = Path(output).resolve()
    if not output.is_relative_to(OUT.resolve()):
        raise ValueError("Only complete_study or a subdirectory is writable")
    started = time.perf_counter()
    config = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    meta = inventory(config)
    identity = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    for directory in ["manifests", "configs", "logs", "checkpoints", "rq1", "figures"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    folder = output / "rq1"
    marker = output / "configs/run_identity.json"
    if marker.exists() and json.loads(marker.read_text())["identity"] != identity:
        raise ValueError("Protocol, inputs, versions or code changed. Specify a fresh --run-name.")
    save_json(marker, dict(identity=identity))
    (output / "configs/protocol.yaml").write_bytes(PROTOCOL.read_bytes())
    log = output / "logs/run.log"

    def note(message):
        line = f"{timestamp()} {message}"
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            print(line, file=f)

    note(f"RQ1 {identity} start")
    domains = prepare(config, folder)
    splits = pd.DataFrame([r for domain in domains for r in domain.manifest()])
    splits["households"] = splits.households.astype("Int64")
    splits.to_csv(output / "manifests/splits.csv", index=False)
    dirs = []
    for d in domains:
        note(f"{d.name} validated disjoint splits, starting")
        status = checkpoint(d, config, output / "checkpoints", identity)
        dirs.append(output / "checkpoints" / d.name.replace(" ", "_"))
        note(f"{d.name} checkpoint {status}")
    for name in ["metrics", "roc", "calibration"]:
        table = pd.concat([pd.read_parquet(p / f"{name}.parquet") for p in dirs], ignore_index=True)
        if name == "metrics":
            assert len(table) == 1600 and not table.duplicated(["table", *KEYS]).any()
            for title, part in table.groupby("table", sort=False):
                part.drop(columns="table").to_csv(folder / f"{title}.csv", index=False)
            baseline_rows = table[table["table"].isin(["external_validation", "reference_gap"])]
            differences = reconcile(baseline_rows, config, folder)
        else:
            table.to_csv(folder / f"{name}.csv", index=False)
    note(f"Notebook 14 reproduced. Max absolute differences {differences}")
    from .rq1_plots import draw_figures
    draw_figures(output)
    assert inventory(config) == meta
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    files = [*folder.glob("*.csv"), *(output / "figures").glob("*"), output / "manifests/splits.csv"]
    manifest = dict(**meta, identity=identity, git_head_at_export=git.stdout.strip(),
                    plotting_sha256=digest(ROOT / "src/rq1_plots.py"), baseline_max_errors=differences,
                    files={p.relative_to(output).as_posix(): digest(p) for p in files},
                    finished=timestamp(), seconds=time.perf_counter() - started,
                    repetitions=config["bootstrap"]["repetitions"], scope="RQ1 only, fixed predictions")
    save_json(output / "manifests/rq1.json", manifest)
    note(f"RQ1 complete in {manifest['seconds']:.2f}s")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", help="New child directory of complete_study for independent recomputation")
    args = parser.parse_args()
    run(OUT / args.run_name if args.run_name else OUT)
