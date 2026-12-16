"""Validate aggregate tables and every bootstrap draw. Optionally refit in a new folder."""
import argparse
import json
from .rq1 import OUT, ROOT, KEYS, digest, run, save_json, timestamp
from .rq1_metrics import METRICS
import numpy as np
import pandas as pd
from PIL import Image


def verify(output):
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    manifest = json.loads((output / "manifests/rq1.json").read_text())
    assert manifest["protocol_sha256"] == digest(output / "configs/protocol.yaml")
    assert manifest["notebook14_sha256"] == digest(ROOT / "notebooks/14_ifls_transfer.ipynb")
    for file, sha in manifest["files"].items():
        assert digest(output / file) == sha, file
    for name, sha in manifest["code_sha256"].items():
        assert digest(ROOT / "src" / name) == sha, name
    assert digest(ROOT / "src/rq1_plots.py") == manifest["plotting_sha256"]
    images = list((output / "figures").glob("*.png"))
    assert len(images) == 7
    for file in images:
        with Image.open(file) as img:
            assert min(img.info["dpi"]) > 299.9
            img.verify()
        assert file.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    tables = output / "rq1"
    pairs = pd.read_csv(tables / "baseline_comparison.csv")
    assert len(pairs) == 120 and pairs.match.all()
    checkpoints = sorted((output / "checkpoints").glob("*/complete.json"))
    assert len(checkpoints) == 5
    verified = []
    for checkpoint in checkpoints:
        info = json.loads(checkpoint.read_text())
        assert info["identity"] == manifest["identity"]
        for filename, sha in info["files"].items():
            assert digest(checkpoint.parent / filename) == sha
        draws = pd.read_parquet(checkpoint.parent / "bootstrap.parquet")
        assert len(draws) == 32000 and np.isfinite(draws[METRICS]).all().all()
        index = ["table", "model", "method", "repetition"]
        assert not draws.duplicated(index).any()
        assert set(draws.repetition) == set(range(1, 1001))
        target, = draws.target.unique()
        values = draws.set_index(index)[METRICS].sort_index()
        for model in ("LR spline", "XGBoost"):
            def get(table, method):
                return values.loc[(table, model, method), :].to_numpy()
            m0 = get("external_validation", "M0")
            np.testing.assert_array_equal(get("reference_gap", "Target-trained minus M0"),
                                          get("external_validation", "Target-trained") - m0)
            np.testing.assert_array_equal(get("degradation", "Source-dev"),
                                          get("external_validation", "Source-dev") - get("internal_validation", "Source-dev"))
            for variant in values.loc[("sensitivity", model), :].index.get_level_values(0).unique():
                np.testing.assert_array_equal(get("sensitivity_gap", variant), get("sensitivity", variant) - m0)
        for name, rows in draws.groupby("table"):
            exported = pd.read_csv(tables / f"{name}.csv")
            exported = exported[exported.target.eq(target)].set_index(KEYS)
            assert exported.boot_valid.eq(1000).all() and exported.index.is_unique
            for (model, method), group in rows.groupby(["model", "method"]):
                actual = exported.loc[[(target, model, method, m) for m in METRICS], ["ci_low", "ci_high"]]
                np.testing.assert_allclose(actual, np.quantile(group[METRICS], [.025, .975], axis=0).T, atol=1e-12)
        verified.append(target)
    return dict(targets=verified, aggregate_rows=1600, bootstrap_rows=160000, baseline_matches=len(pairs),
                png_pdf_pairs=len(images), identity=manifest["identity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Recompute from scratch in a separate directory")
    args = parser.parse_args()
    status = verify(OUT)
    if args.replay:
        new = OUT / ("replay_" + timestamp().split(".")[0].replace(":", ""))
        new.mkdir(exist_ok=False)
        replay_status = verify(run(new))
        assert replay_status == status
        same = []
        for path in [*OUT.glob("rq1/*.csv"), OUT / "manifests/splits.csv", *OUT.glob("checkpoints/*/*.parquet")]:
            rel = path.relative_to(OUT)
            assert digest(path) == digest(new / rel), rel
            same.append(rel.as_posix())
        status.update(replay=new.name, byte_identical=sorted(same), verified_utc=timestamp())
        save_json(OUT / "manifests/verification.json", status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
