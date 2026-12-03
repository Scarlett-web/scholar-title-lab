"""Rebuild the formal scorecard from raw records and frozen prediction files (CPU only)."""
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from openpyxl import load_workbook
from sklearn.metrics import auc, classification_report, precision_recall_curve, roc_curve

FREEZE = Path("configs/frozen.json")
SCOPES = {"official": 1000, "nonempty": 976, "strict": 806}
EXPECTED_EXPERIMENTS = ({(f"M{i}", 42) for i in range(15)}
                        | {(m, 42) for m in ("max", "min", "multi_weighted", "multi_format",
                                               "format_only", "M14-frozen", "M14-no-structure")}
                        | {(m, seed) for m in ("M6", "M8") for seed in (123, 2026)})


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def near_keys(title):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", title).casefold())
    result = {" ".join(words)}
    if len(words) >= 8:
        result.update((" ".join(words[1:]), " ".join(words[:-1])))
    return result


def development():
    dev_ids = {}
    groups = {}
    signatures = {}
    sizes = {}
    for split in ("train", "validation"):
        sizes[split] = 0
        for row in jsonl(f"data/processed/{split}.jsonl"):
            sid = row["id"]
            check(sid not in dev_ids, f"Repeated development ID {sid}")
            dev_ids[sid] = (split, row["label"], row["group"], row["source"], row["row"], row["title"])
            check(groups.setdefault(row["group"], split) == split, f"Group crosses splits {sid}")
            for key in near_keys(row["title"]):
                check(signatures.setdefault(key, split) == split, f"Near-repeat crosses splits {sid}")
            sizes[split] += 1
    check(sizes == {"train": 169567, "validation": 42392}, "Unexpected development denominators")
    manifest_path = Path("data/splits/manifest.jsonl")
    counts = Counter()
    kept = set()
    manifest_ids = set()
    for row in jsonl(manifest_path):
        sid = row["id"]
        check(sid not in manifest_ids, f"Repeated manifest ID {sid}")
        manifest_ids.add(sid)
        counts[row["reason"]] += 1
        if row["reason"] == "keep":
            check(dev_ids[sid][:-1] == tuple(row[k] for k in ("split", "label", "group", "source", "row")),
                  f"Development row disagrees with split manifest {sid}")
            kept.add(sid)
        else:
            check(row["split"] == "excluded" and sid not in dev_ids, f"Excluded row in development {sid}")
    check(kept == dev_ids.keys(), "Manifest does not cover exactly the retained development IDs")
    for stem, prefix, label in (("positive_trainingSet", "pos", 0), ("negative_trainingSet", "neg", 1)):
        with (Path("raw") / stem).open(encoding="gb18030", errors="strict", newline="") as stream:
            for line_no, line in enumerate(stream, 1):
                sid = f"{prefix}-{line_no}"
                manifest_ids.remove(sid)
                if sid in kept:
                    split, y, group, source, original_line, text = dev_ids[sid]
                    check((y, source, original_line, text) == (label, stem, line_no, line.rstrip("\r\n")),
                          f"Development text or label differs from original line {sid}")
    check(not manifest_ids, "Split manifest contains IDs without source lines")
    return signatures.keys(), kept, {"sizes": sizes, "dispositions": dict(counts),
                                    "groups": len(groups), "signature_count": len(signatures),
                                    "manifest_sha256": sha(manifest_path)}


def official_identities(signatures, dev_ids):
    rows = list(jsonl("data/processed/test.jsonl"))
    check(len(rows) == 1000, "Expected 1000 physical processed test rows")
    book = load_workbook("raw/testSet-1000.xlsx", read_only=True, data_only=True)
    try:
        data = iter(book.active.values)
        check(next(data) == ("id", "title given by manchine", "Y/N", "original title"),
              "Unrecognized workbook layout")
        for number, (source, row) in enumerate(zip(data, rows, strict=True), 2):
            paper, raw_title, flag, reference = source
            text = "" if raw_title is None else str(raw_title)
            check(flag in ("Y", "N", None), f"Unknown label at workbook row {number}")
            y = {"Y": 0, "N": 1, None: None}[flag]
            sid = f"test-{number}"
            check((sid, number, paper, flag, text, y, reference) ==
                  tuple(row[k] for k in ("id", "row", "source_id", "raw_label", "title", "label", "reference_title")),
                  f"Processed test row differs from workbook row {number}")
            check(sid not in dev_ids, f"Official ID in development {sid}")
            near = any(key in signatures for key in near_keys(text))
            check(near == row["near_development"], f"Strict-deletion mask differs at {sid}")
    finally:
        book.close()
    scopes = {
        "official": {r["id"] for r in rows if r["label"] is not None},
        "nonempty": {r["id"] for r in rows if r["label"] is not None and r["title"].strip()},
        "strict": {r["id"] for r in rows if r["label"] is not None and not r["near_development"]},
    }
    check({s: len(v) for s, v in scopes.items()} == SCOPES, "Unexpected official scope denominators")
    return {r["id"]: r for r in rows}, scopes


def independent_metrics(rows, total):
    y = np.asarray([row["label"] for row in rows], dtype=int)
    p = np.asarray([row["prediction"] for row in rows], dtype=int)
    scores = np.asarray([row["score"] for row in rows])
    report = classification_report(y, p, labels=[0, 1], target_names=["correct", "wrong"],
                                   output_dict=True, zero_division=0)
    tn, fp, fn, tp = (int(np.sum((y == a) & (p == b))) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)))
    fpr, tpr, _ = roc_curve(y, scores, pos_label=1)
    precision, recall, _ = precision_recall_curve(y, scores, pos_label=1)
    result = dict(n=len(rows), coverage=len(rows) / total, tn=tn, fp=fp, fn=fn, tp=tp,
                  accuracy=float(np.mean(y == p)), balanced_accuracy=report["macro avg"]["recall"],
                  macro_f1=report["macro avg"]["f1-score"], weighted_f1=report["weighted avg"]["f1-score"],
                  micro_f1=2 * (tn + tp) / (2 * (tn + tp) + 2 * (fp + fn)),
                  roc_auc=auc(fpr, tpr),
                  average_precision=float(np.sum((recall[:-1] - recall[1:]) * precision[:-1])))
    for category in ("correct", "wrong"):
        for name, key in (("f1", "f1-score"), ("recall", "recall"), ("precision", "precision")):
            result[category + "_" + name] = report[category][key]
    return result


def one_experiment(eid, cfg, raw_test, scopes, tables, freeze_hash):
    pred_path = Path(f"results/predictions/{eid}.jsonl")
    published = sha(pred_path)
    timing = json.loads(Path(f"results/logs/{eid}.json").read_text())
    check((timing["freeze_hash"], timing["prediction_hash"]) == (freeze_hash, published), f"Prediction identity {eid}")
    rows = {}
    for row in jsonl(pred_path):
        sid = row["sample_id"]
        check(sid not in rows, f"Duplicate prediction {eid}/{sid}")
        original = raw_test[sid]
        for key in ("title", "source_id", "label", "raw_label", "near_development"):
            check(row[key] == original[key], f"{eid}/{sid} inconsistent {key}")
        check((row["experiment_id"], row["model_id"], row["seed"], row["checkpoint_id"]) ==
              (eid, cfg["model_id"], cfg["seed"], f"{freeze_hash}/{eid}"), f"Run identity mismatch {eid}/{sid}")
        y, p = row["label"], row["prediction"]
        empty = not original["title"].strip()
        check(p in (0, 1) and row["correct"] == (None if y is None else p == y), f"Invalid decision {eid}/{sid}")
        check(empty == row["empty_rule"], f"Empty mask differs {eid}/{sid}")
        score, margin = row["score"], row["raw_margin"]
        if empty:
            check(p == 1 and margin is None and score == 1, f"Empty rule differs {eid}/{sid}")
        else:
            check(math.isfinite(margin) and math.isfinite(score), f"Nonfinite row {eid}/{sid}")
            threshold = cfg["threshold"]
            expected = int(margin >= threshold if cfg["wrong_on_tie"] else margin > threshold)
            check(p == expected and abs(score - 2 * math.atan(margin) / math.pi) < 1e-12, f"Margin differs {eid}/{sid}")
        rows[sid] = row
    check(rows.keys() == raw_test.keys(), f"Coverage differs {eid}")
    evidence = {"prediction_sha256": published, "records": len(rows), "scopes": {}}
    for scope, ids in scopes.items():
        entry = tables[scope][eid]
        check(entry["freeze_hash"] == freeze_hash and entry["prediction_hash"] == published and
              entry["scope"] == scope and entry["model_id"] == cfg["model_id"] and
              int(entry["seed"]) == cfg["seed"] and entry["train_scope"] == "full" and
              float(entry["threshold"]) == cfg["threshold"], f"Published table identity mismatch {scope}/{eid}")
        checked = independent_metrics([rows[sid] for sid in sorted(ids)], len(raw_test))
        diff = {k: abs(float(entry[k]) - estimate) for k, estimate in checked.items()}
        check(all(v <= 1e-12 for v in diff.values()), f"Metric discrepancy {scope}/{eid}: {diff}")
        evidence["scopes"][scope] = {"metrics": checked, "max_abs_error": max(diff.values())}
    return evidence


def main():
    paths = {s: Path(f"results/metrics/{s}.csv") for s in SCOPES}
    required = [FREEZE, *paths.values()]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Awaiting formal artifacts: " + ", ".join(missing))
    manifest = json.loads(FREEZE.read_text())
    freeze_hash = sha(FREEZE)
    identity = json.loads(Path("data/splits/identity.json").read_text())
    check(identity == manifest["data"], "Freeze does not match split identity")
    experiments = manifest["experiments"]
    check(len(experiments) == 26 and {(r["model_id"], r["seed"]) for r in experiments.values()} == EXPECTED_EXPERIMENTS,
          "Wrong frozen experiment matrix")
    expected = {**manifest["code"], **manifest["pretrained"], **identity["hashes"]}
    for cfg in experiments.values():
        expected.update(cfg["files"])
    verified = {}
    for path, digest in expected.items():
        verified[path] = sha(path)
        check(verified[path] == digest, f"Frozen SHA-256 differs {path}")
    initial_audit = Path("docs/data_audit.md").read_text()
    for path, digest in verified.items():
        if path.startswith(("raw/", "references/")):
            check(any(path in line and digest in line for line in initial_audit.splitlines()),
                  f"Teacher original mismatches initial audit {path}")
    signatures, dev_ids, provenance = development()
    check(provenance["dispositions"] == identity["dispositions"] and provenance["groups"] == identity["n_groups"],
          "Manifest grouping differs from frozen audit")
    raw_test, scopes = official_identities(signatures, dev_ids)
    tables = {}
    for scope, path in paths.items():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            table = list(csv.DictReader(stream))
        tables[scope] = {r["experiment_id"]: r for r in table}
        check(len(table) == len(experiments) and tables[scope].keys() == experiments.keys(),
              f"Duplicate or missing experiments in {scope}")
    checked = {eid: one_experiment(eid, cfg, raw_test, scopes, tables, freeze_hash)
               for eid, cfg in experiments.items()}
    evidence = {"status": "verified", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "method": "Independent workbook/manifest alignment, SHA-256; sklearn classification_report, "
                          "ROC trapezoidal integral, staircase PR integral, direct confusion counts.",
                "sklearn": sklearn.__version__, "script_sha256": sha(__file__), "freeze_sha256": freeze_hash,
                "source_workbook_rows": len(raw_test), "n_prediction_rows": sum(r["records"] for r in checked.values()),
                "n_experiments": len(checked), "n_experiment_scopes": len(checked) * len(SCOPES),
                "denominators": {s: len(ids) for s, ids in scopes.items()}, "absolute_tolerance": 1e-12,
                "scope_classes": {s: dict(Counter(raw_test[i]["label"] for i in ids)) for s, ids in scopes.items()},
                "tables_sha256": {s: sha(p) for s, p in paths.items()}, "development_provenance": provenance,
                "verified_frozen_files": verified, "experiments": checked}
    output = Path("logs/independent-final-check.json")
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(output)
    print(f"Verified {len(checked)} experiments, {evidence['n_prediction_rows']} predictions and "
          f"{len(verified)} frozen files. Evidence: {output}")


if __name__ == "__main__":
    main()
