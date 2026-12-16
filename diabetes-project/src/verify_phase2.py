"""Audit the synthetic archive without accessing either survey."""
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from PIL import Image

from .phase2_validation import OUTPUT, identity, summarize, digest


def verify_checkpoint():
    if not __debug__:
        raise RuntimeError("Run without -O")
    info = json.loads((OUTPUT / "checkpoint.json").read_text())
    path = OUTPUT / info["relative_path"]
    assert info["identity"] == identity()[0]
    assert digest(path / "manifest.json") == info["manifest_sha256"]
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["synthetic_only"] and not manifest["smoke"] and manifest["identity"] == info["identity"]
    for name, sha in manifest["artifacts"].items():
        assert digest(path / name) == sha, name
    frames = []
    for part in sorted(path.glob("*.parquet")):
        meta = json.loads(part.with_suffix(".json").read_text())
        assert digest(part) == meta["sha256"] and meta["identity"] == info["identity"]
        rows = pd.read_parquet(part)
        assert len(rows) == meta["repetitions"] and rows.repetition.is_unique
        assert rows.repetition.tolist() == list(range(len(rows)))
        assert len(rows) == (1000 if rows.truth.iat[0] == "M0" else 500)
        assert rows["selected"].le(rows["full"]).all()
        assert rows["selected"].gt(rows["truth"]).equals(rows["over_update"])
        # Replay every reached gate from the stored inference likelihoods.
        for j in range(3):
            tested = rows[rows.tested > j]
            if tested.empty:
                continue
            assert tested[f"step{j}_null"].eq(f"M{j}").all()
            assert tested[f"step{j}_alternative"].eq(tested.full).all()
            p = tested[f"step{j}_p_value"]
            assert p.between(0, 1).all()
            if j:
                assert (tested[f"step{j-1}_p_value"] < .05).all()
            assert tested.loc[p >= .05, "selected"].eq(f"M{j}").all()
            if tested[f"step{j}_kind"].eq("lrt").all():
                full = tested.full.iat[0]
                stat = 2*(tested[f"{full}_test_ll"] - tested[f"M{j}_test_ll"])
                np.testing.assert_allclose(stat, tested[f"step{j}_statistic"], atol=1e-7)
                np.testing.assert_allclose(p, chi2.sf(stat.clip(lower=0), tested[f"step{j}_df"]), atol=1e-10)
        frames.append(rows)
    combined = pd.concat(frames, ignore_index=True)
    assert len(frames) == 16 and len(combined) == 13000 == manifest["total_repetitions"]
    assert combined.seed.is_unique
    common = combined.loc[combined.model.isna()]
    family = combined.loc[combined.model.notna()]
    def compare(expected, filename, keys):
        actual = pd.read_csv(path / filename)
        pd.testing.assert_frame_equal(expected.set_index(keys).sort_index(), actual.set_index(keys).sort_index(),
                                      check_dtype=False, atol=1e-12, rtol=1e-12)
    compare(summarize(common), "simulation_summary.csv", ["design", "truth", "n"])
    compare(pd.concat([summarize(group).assign(model=model, revision_rank=group.revision_rank.iat[0])
                       for model, group in family.groupby("model")]), "family_null.csv", ["model", "design"])
    integrated = pd.read_csv(path / "integration_decisions.csv")
    assert len(integrated) == 28 and integrated.groupby("n_labels").sample_hash.nunique().eq(1).all()
    assert (integrated.n_positive + integrated.n_negative).eq(integrated.n_labels).all()
    assert integrated.loc[integrated.n_labels.eq(0), "selected"].eq("M0").all()
    metrics = pd.read_csv(path / "integration_predictions.csv")
    assert len(metrics) == 112 and np.isfinite(metrics[["auroc", "log_loss", "o_e", "brier"]]).all().all()
    zero = pd.read_csv(path / "zero_label.csv")
    assert len(zero) == 20
    assert zero[zero.scenario.eq("label_shift")].status.eq("ok").all()
    assert zero[zero.status.eq("unavailable")].reason.tolist() == ["lack_of_support"]*2
    anchors = zero[zero.method.eq("U0-pi")]
    np.testing.assert_allclose(anchors.achieved_mean, .12 * anchors.factor, atol=1e-10)
    assert zero[zero.method.eq("U0-EM")].converged.all()
    shift = pd.read_csv(path / "shift.csv")
    assert not shift.metric.isin(["prevalence_target","prevalence_delta"]).any()
    images = list(path.glob("*.png"))
    assert len(images) == 2
    for name in images:
        with Image.open(name) as img:
            assert min(img.info["dpi"]) >= 299.9
            img.verify()
        assert name.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    return dict(identity=info["identity"], repetitions=len(combined), synthetic_only=True,
                checkpoint_files=len(frames), integration_arms=len(metrics), zero_label_rows=len(zero),
                png_pdf_pairs=len(images))


if __name__ == "__main__":
    print(json.dumps(verify_checkpoint(), indent=2))
