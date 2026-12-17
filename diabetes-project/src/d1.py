"""NHANES only. Run python -m src.d1 --smoke, then python -m src.d1."""
from .rq1 import ROOT, OUT, PROTOCOL, fit, digest, timestamp, save_json
from .study_data import split_domains, FEATURES as F, LABEL as Y
from .model_updating import LEVELS, frozen_scores, fit_updates
from .update_evaluation import label_indices, sample_summary
from .phase2_validation import decision_log
from .shift_diagnosis import diagnose
from .zero_label import fit_em, fit_pi, fit_iw, source_calibration, PREVALENCE_FACTORS
from .rq1_metrics import evaluate, METRICS, bootstrap_counts, summarize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, json, hashlib, time, itertools
import yaml
import pandas as pd
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

D = OUT / "rq2/d1"
CONFIG = ROOT / "protocol_d1.yaml"
SPEC = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
BASE = yaml.safe_load(PROTOCOL.read_text(encoding="utf8"))
INPUT = ROOT / "data/processed/nhanes_2015_2018.parquet"
MODELS = list(BASE["models"])
ZERO = ["M0","U0-EM","U0-IW"]


def signature():
    paths = [CONFIG, PROTOCOL, ROOT/"protocol_phase2.yaml", ROOT/"protocol_phase2_1.yaml", INPUT]
    paths += [ROOT/"src"/(s+".py") for s in ("d1","rq1","study_data","utils","rq1_metrics","model_updating",
              "zero_label","shift_diagnosis","phase2_validation","update_evaluation")]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def domains():
    if digest(INPUT) != json.loads((OUT/"manifests/rq1.json").read_text())["data_sha256"][INPUT.relative_to(ROOT).as_posix()]:
        raise ValueError("NHANES hash")
    frame = pd.read_parquet(INPUT, columns=["SEQN",*F,Y]).set_index("SEQN")
    # Stop before the external branch, never construct/load an external cohort.
    data = list(itertools.islice(split_domains(frame, None, BASE), 4))
    assert [d.name for d in data] == SPEC["domains"]
    old = pd.read_csv(OUT/"manifests/splits.csv")
    for d in data:
        for r in d.manifest():
            ref = old[(old.target==d.name)&(old.role==r["role"])].iloc[0]
            assert ref.ordered_index_sha256 == r["ordered_index_sha256"]
    return data


def metric(y,p):
    values = evaluate(y,p,np.ones((1,len(y))))[0]
    if not np.isfinite(values[5]):
        raise ValueError("Invalid loss")
    return dict(zip(METRICS,values))


def setup(d,model):
    src,tr,te = d.source,d.target_train,d.target_test
    y = te[Y].to_numpy(int)
    pipe = fit(BASE,model,src,F)
    train,test = [frozen_scores(pipe,a[F]) for a in (tr,te)]
    shift = diagnose(src[F],tr[F],frozen_scores(pipe,src[F]).p,train.p,source_y=src[Y])
    held = fit(BASE,model,d.development,F)
    check = source_calibration(d.source_test[Y],frozen_scores(held,d.source_test[F]).p)
    local = fit(BASE,model,tr,F)
    constant = {"M0":metric(y,test.p),"Target-trained":metric(y,frozen_scores(local,te[F]).p)}
    methods = [fit_em(train.p,src[Y].mean()),fit_iw(src[F],src[Y],tr[F],BASE,model),
               fit_iw(src[F],src[Y],tr[F],BASE,model,exclude_race=True)]
    methods += [fit_pi(train.p,tr[Y].mean(),factor=f,provenance="oracle_train") for f in PREVALENCE_FACTORS]
    predictions = {"M0":test.p}
    diagnostics = [dict(method="M0",status="ok",**{"heldout_"+k:v for k,v in check.items()})]
    for m in methods:
        name = m.method + (f"-{m.diagnostics['factor']}" if m.method=="U0-pi" else "")
        diagnostics.append(dict(method=name,status=m.status,reason=m.reason,**m.diagnostics))
        if m.status=="ok":
            predictions[name]=m.predict(te[F] if m.pipeline is not None else test.p)
            constant[name]=metric(y,predictions[name])
    return train,test,y,constant,shift,pd.DataFrame(diagnostics),predictions


def compare_zero(target,y,predictions):
    plan=bootstrap_counts(target.index,1000,42)
    rows=[]
    for name,p in predictions.items():
        values=evaluate(y,p,plan)
        if name=="M0":
            baseline=values
        for comparison,arr in [("level",values),("minus_M0",values-baseline)]:
            for row in summarize(arr,.95):
                rows.append(dict(method=name,comparison=comparison,**row))
    return pd.DataFrame(rows)


def scenario(d,idx,model,cache,rep,n):
    train,test,y,constant=cache[:4]
    pos=label_indices(len(d.target_train),n,idx,rep)
    local=d.target_train.iloc[pos]
    labels=local[Y].to_numpy(int)
    path=fit_updates(train.subset(pos),labels)
    tag=dict(target=d.name,model=model,repetition=rep,n_labels=n,seed=f"42-{idx}-{rep}")
    sample=dict(tag,**sample_summary(pos,labels),source_rate=d.source[Y].mean(),
                released_rate=labels.mean() if n else np.nan)
    sample["prevalence_delta"]=sample["released_rate"]-sample["source_rate"]
    scores=constant.copy()
    if n:
        for m in LEVELS[1:]:
            if path.candidates[m].available:
                scores[m]=metric(y,path.predict(test,m))
        for m,frame in [("Local-only",local),("Pooled",pd.concat([d.source,local]))]:
            if frame[Y].nunique()<2:
                continue
            try:
                pipe=fit(BASE,model,frame,F)
                p=pipe.predict_proba(d.target_test[F])[:,1].astype(float)
            except (ValueError,ConvergenceWarning,np.linalg.LinAlgError) as exc:
                sample[m+"_error"]=str(exc)[:180]
                continue
            scores[m]=metric(y,p)
    decisions=[dict(**tag,alpha=a,**decision_log(path,a)) for a in SPEC["alpha"]] if n else []
    peers=LEVELS if n else ZERO
    oracle=min((k for k in peers if k in scores),key=lambda k:scores[k]["log_loss"])
    rows=[]
    def record(request,eff,reason=""):
        row=dict(**tag,method=request,effective=eff,reason=reason,status="ok" if not reason else "fallback")
        if eff not in scores:
            row["status"]="unavailable"
        else:
            row.update(scores[eff])
            if eff in peers:
                row["regret"]=row["log_loss"]-scores[oracle]["log_loss"]
        rows.append(row)
    for m in LEVELS:
        record(m,*path.resolve(m))
    record("Target-trained","Target-trained")
    record("Pooled","Pooled" if n else "M0","" if not n or "Pooled" in scores else "fit_failed")
    record("Local-only","Local-only","" if "Local-only" in scores else
           ("no_labels" if not n else "single_class" if len(set(labels))<2 else "fit_failed"))
    if not n:
        for m in ZERO[1:]:
            record(m,m,"" if m in scores else "see_zero_diagnostics")
    record("Oracle",oracle)
    for row in decisions:
        row.update(scores[row["selected"]])
        row["regret"]=row["log_loss"]-scores[oracle]["log_loss"]
    return sample,rows,decisions


def run(smoke=False):
    if not __debug__:
        raise RuntimeError("Checks required")
    key=signature()
    folder=D/"smoke" if smoke else D
    folder.mkdir(exist_ok=True,parents=True)
    if not smoke:
        assert json.loads((D/"smoke/complete.json").read_text())["inputs"]==key
    marker=folder/"inputs.json"
    if marker.exists():
        assert json.loads(marker.read_text())==key
    else:
        save_json(marker,key)
    def log(msg):
        with (folder/"run.log").open("a") as f:
            print(timestamp(),msg,file=f)
        print(msg,flush=True)
    start=time.perf_counter()
    for idx,d in enumerate(domains()):
        if smoke and idx: break
        for model in MODELS:
            directory=folder/f"{idx}_{model.split()[0]}"
            directory.mkdir(exist_ok=True)
            def export(name,frame):
                frame.assign(target=d.name,model=model).to_csv(directory/(name+".csv"),index=False)
            cache=setup(d,model)
            export("shift",cache[4])
            export("zero_diagnostics",cache[5])
            if not smoke:
                export("zero",compare_zero(d.target_test,cache[2],cache[6]))
            def task(pair):
                return scenario(d,idx,model,cache,*pair)
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start_rep in range(0,1 if smoke else 100,10):
                    stamp=directory/f"batch{start_rep}.json"
                    if stamp.exists():
                        for file,sha in json.loads(stamp.read_text()).items():
                            assert digest(directory/file)==sha
                        continue
                    pairs=itertools.product(range(start_rep,start_rep+(1 if smoke else 10)),SPEC["budgets"])
                    samples,rows,logs=zip(*pool.map(task,pairs))
                    files={}
                    for kind,items in [("samples",samples),("metrics",sum(rows,[])),("decisions",sum(logs,[]))]:
                        path=directory/f"{kind}{start_rep}.parquet"
                        pd.DataFrame(items).to_parquet(path,index=False,compression="zstd")
                        files[path.name]=digest(path)
                    save_json(stamp,files)
                    log(f"{directory.name} batch {start_rep} complete")
    assert signature()==key
    save_json(folder/"complete.json",dict(inputs=key,smoke=smoke,utc=timestamp(),seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
