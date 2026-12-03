"""Freeze all selected checkpoints, evaluate once, and independently recompute tables."""
import argparse
from datetime import datetime,timezone
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import registry
from .data import read_rows, save_json, write_rows, fingerprint
from .evaluation import metrics
from .analysis import PRIMARY, REPS

FREEZE=Path("configs/frozen.json")
MAIN={f"M{i}" for i in range(15)}
VARIANTS={"max","min","multi_weighted","multi_format","format_only","M14-frozen","M14-no-structure"}

INFERENCE_SOURCE = tuple("scholar_title/" + name + ".py" for name in
                         ("registry", "deep", "classic", "decision", "structure", "data", "evaluation", "official"))


def freeze():
    if FREEZE.exists():
        raise FileExistsError("Frozen manifest already exists")
    entries=registry.completed()
    required={(name,42) for name in MAIN|VARIANTS}|{(name,seed) for name in ("M6","M8") for seed in (123,2026)}
    # Extra exploratory runs may be present in the same registry.
    entries = {eid: entry for eid, entry in entries.items()
               if (entry[1], entry[2]) in required and eid == f"{entry[3]}_{entry[1]}_s{entry[2]}"}
    actual = {(m, seed) for _, m, seed, _ in entries.values()}
    if required != actual:
        raise ValueError(f"Awaiting configured runs: {sorted(required - actual)}")
    from .deep import hash_files

    identity = json.loads(Path("data/splits/identity.json").read_text())
    split_hashes = {"classic": {}, "deep": {}}
    for split in ("train", "validation"):
        target = Path(f"data/processed/{split}.jsonl")
        digest = fingerprint(target)
        if digest != identity["hashes"][str(target)]:
            raise ValueError(f"Development split differs from its manifest: {split}")
        split_hashes["classic"][split + "_sha256"] = digest
        split_hashes["deep"][split + "_sha"] = hash_files([target])
    encoder_hashes = {}
    for name in ("bert", "scibert"):
        files = [p for p in (Path("cache/models") / name).iterdir() if p.is_file()
                 and p.suffix in {".bin", ".safetensors", ".json", ".txt", ".model"}]
        encoder_hashes[name] = hash_files(files)
    experiment={}
    for eid,(p,m,seed,family) in entries.items():
        cfg = json.loads((p / ("meta.json" if family == "classic" else "config.json")).read_text())
        if any(cfg[key] != value for key, value in split_hashes[family].items()):
            raise ValueError(f"Run was fitted with a different development split: {eid}")
        if family == "deep":
            encoder = "scibert" if m in ("M12", "M13") else "bert"
            if cfg["encoder_sha"] != encoder_hashes[encoder]:
                raise ValueError(f"Run was fitted with a different pretrained encoder: {eid}")
        files=[p/"model.joblib",p/"meta.json"] if family=="classic" else [
            p/"config.json",p/"best.json",p/"completion.json",p/"history.json",p/("svm.joblib" if (p/"svm.joblib").exists() else "best.pt")]
        if (p/"structure.joblib").exists():
            files.append(p/"structure.joblib")
        experiment[eid]=dict(model_id=m,seed=seed,family=family,folder=str(p),
                             files={str(f):fingerprint(f) for f in files},threshold=0,
                             wrong_on_tie=family=="deep")
    src=sorted(Path("scholar_title").glob("*.py"))
    model_files=[p for p in Path("cache/models").glob("*/*") if p.is_file() and p.name not in ("repo.json","README.md")]
    save_json(FREEZE,dict(utc=datetime.now(timezone.utc).isoformat(),experiments=experiment,
              data=identity,
              code={str(p):fingerprint(p) for p in src},pretrained={str(p):fingerprint(p) for p in model_files},
              endpoint="wrong_f1",ranking="2/pi * atan(raw class-1 margin); empty is 1",
              comparisons=PRIMARY, bootstrap_reps=REPS,
              statistics="Paired stratified percentile bootstrap B=2000; exact two-sided McNemar with Holm on six primary pairs."))

def run():
    manifest=json.loads(FREEZE.read_text())
    for p,h in {**manifest["pretrained"],**manifest["data"]["hashes"]}.items():
        if fingerprint(p)!=h:
            raise ValueError(f"Data or base model differs from freeze: {p}")
    for p in INFERENCE_SOURCE:
        if fingerprint(p)!=manifest["code"][p]:
            raise ValueError(f"Inference source changed since freeze: {p}")
    freeze_hash = fingerprint(FREEZE)
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    rows=read_rows("test")
    for eid,entry in manifest["experiments"].items():
        for p,h in entry["files"].items():
            if fingerprint(p)!=h: raise ValueError(f"Changed checkpoint: {p}")
        path=Path(entry["folder"])
        output=Path("results/predictions")/(eid+".jsonl")
        timing=Path("results/logs")/(eid+".json")
        if output.exists() and timing.exists():
            log=json.loads(timing.read_text())
            if log["prediction_hash"]!=fingerprint(output) or log["freeze_hash"]!=freeze_hash:
                raise ValueError(f"Changed historical result at {output}")
            continue
        start=time.perf_counter()
        model=registry.Adapter(path, entry["family"])
        loaded=time.perf_counter()
        pred,score,margin,tf,th=model.measured([r["title"] for r in rows])
        elapsed=time.perf_counter()-loaded
        records=[]
        for r,p,s,v in zip(rows,pred,score,margin,strict=True):
            records.append(dict(sample_id=r["id"],source_id=r["source_id"],title=r["title"],raw_label=r["raw_label"],
                                label=r["label"],prediction=int(p),score=float(s),raw_margin=float(v) if np.isfinite(v) else None,
                                empty_rule=not r["title"].strip(),near_development=r["near_development"],
                                correct=bool(p==r["label"]) if r["label"] is not None else None,
                                experiment_id=eid,model_id=entry["model_id"],seed=entry["seed"],
                                checkpoint_id=freeze_hash+"/"+eid))
        write_rows(output,records)
        costs = training_cost(path, entry["family"])
        save_json(timing, dict(**costs, load_seconds=loaded-start, feature_seconds=tf,
                 head_seconds=th, infer_seconds=elapsed, throughput=len(rows)/elapsed,
                 prediction_hash=fingerprint(output), freeze_hash=freeze_hash))
        print(eid,len(records),flush=True)
        del model
    recompute()

def training_cost(path, family):
    if family == "classic":
        meta = json.loads((path / "meta.json").read_text())
        return dict(train_seconds=meta["fit_seconds"] + meta["embedding_seconds"],
                    train_timing="fit_and_shared_word_vectors", n_train=meta["n_train"],
                    model_bytes=(path / "model.joblib").stat().st_size)

    cfg = json.loads((path / "config.json").read_text())
    invocation = json.loads((path / "completion.json").read_text())["invocation_seconds"]
    base = Path("cache/models") / ("scibert" if cfg["model"] in ("M12", "M13") else "bert")
    # Predictor initializes from this encoder even for a fine-tuned full state dict.
    required = [p for p in base.iterdir() if p.is_file() and p.name not in
                ("source.json", "repo.json", "README.md")]
    if (path / "svm.joblib").exists():
        required.append(path / "svm.joblib")
        seconds, definition = invocation, "frozen_extraction_or_cache_and_svm_search"
    else:
        required.extend([path / "best.pt", path / "structure.joblib"])
        history = json.loads((path / "history.json").read_text())
        seconds = sum(r["seconds"] for r in history)
        definition = "all_completed_training_and_validation_epochs"
    return dict(train_seconds=seconds, train_timing=definition, last_invocation_seconds=invocation,
                n_train=cfg["train_n"], model_bytes=sum(p.stat().st_size for p in required))


def verify_row(row, source, eid, entry, freeze_hash):
    for field in ("source_id", "label", "title", "raw_label", "near_development"):
        if row[field] != source[field]:
            raise ValueError(f"Prediction alignment error: {eid}/{row['sample_id']}/{field}")
    label = row["label"]
    prediction = row["prediction"]
    empty = not source["title"].strip()
    flag = source["raw_label"]
    if flag not in ("Y", "N", None) or label != {"Y": 0, "N": 1, None: None}[flag]:
        raise ValueError(f"Unknown or inconsistent source label: {eid}/{row['sample_id']}")
    identity = (eid, entry["model_id"], entry["seed"], freeze_hash + "/" + eid)
    if identity != (row["experiment_id"], row["model_id"], row["seed"], row["checkpoint_id"]):
        raise ValueError(f"Prediction checkpoint or experiment mismatch: {eid}/{row['sample_id']}")
    if prediction not in (0, 1) or row["empty_rule"] is not empty:
        raise ValueError(f"Invalid prediction or empty flag: {eid}/{row['sample_id']}")
    if row["correct"] is not (None if label is None else label == prediction):
        raise ValueError(f"Invalid correctness flag: {eid}/{row['sample_id']}")
    margin, score = row["raw_margin"], row["score"]
    if empty:
        valid = prediction == 1 and margin is None and score == 1.0
    else:
        if margin is None or not np.isfinite(margin):
            raise ValueError(f"Invalid nonempty margin: {eid}/{row['sample_id']}")
        threshold = entry["threshold"]
        wrong_on_tie = entry.get("wrong_on_tie", entry["family"] == "deep")
        expected = margin >= threshold if wrong_on_tie else margin > threshold
        valid = prediction == expected and np.isclose(score, 2 / np.pi * np.arctan(margin),
                                                       atol=1e-12, rtol=1e-12)
    if not valid:
        raise ValueError(f"Decision or score disagrees with frozen rule: {eid}/{row['sample_id']}")


def recompute():
    freeze=json.loads(FREEZE.read_text())
    freeze_hash = fingerprint(FREEZE)
    test_path = "data/processed/test.jsonl"
    if fingerprint(test_path) != freeze["data"]["hashes"][test_path]:
        raise ValueError("Official data changed after the freeze")
    original_rows = read_rows("test")
    official = {r["id"]: r for r in original_rows}
    if len(official) != len(original_rows):
        raise ValueError("Duplicate official sample ID")
    tables={name:[] for name in ("official","nonempty","strict")}
    for eid,e in freeze["experiments"].items():
        path=Path("results/predictions")/(eid+".jsonl")
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        if len(rows)!=len(official) or {r["sample_id"] for r in rows}!=official.keys():
            raise ValueError(f"Coverage or ID mismatch: {eid}")
        for r in rows:
            verify_row(r, official[r["sample_id"]], eid, e, freeze_hash)
        timing=json.loads((Path("results/logs")/(eid+".json")).read_text())
        if timing["prediction_hash"]!=fingerprint(path) or timing["freeze_hash"]!=freeze_hash:
            raise ValueError(f"Prediction identity mismatch: {eid}")
        for scope,out in tables.items():
            selected=[r for r in rows if r["label"] is not None and
                (scope!="nonempty" or not r["empty_rule"]) and (scope!="strict" or not r["near_development"])]
            m=metrics([r["label"] for r in selected],[r["prediction"] for r in selected],[r["score"] for r in selected],len(official))
            out.append(dict(experiment_id=eid,model_id=e["model_id"],seed=e["seed"],scope=scope,train_scope="full",threshold=e["threshold"],**m,**timing))
    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for name,rows in tables.items():
        target = metrics_dir / f"{name}.csv"
        temporary = target.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(target)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["freeze","run","recompute"])
    {"freeze":freeze,"run":run,"recompute":recompute}[parser.parse_args().command]()
