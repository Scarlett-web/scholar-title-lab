"""Post-hoc analysis of frozen predictions.

Run from the project root with python -m scholar_title.analysis --wrong-label 1
for the project label mapping. No model, decision threshold, or split is fitted here.
"""

import argparse
import csv
import hashlib
import itertools
import json
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .data import fingerprint, write_rows
from .evaluation import metrics as classification_metrics


PRIMARY = (("M2", "M3"), ("M6", "M8"), ("M9", "M10"),
           ("M10", "M11"), ("M11", "M13"), ("M11", "M14"))
DESCRIPTIVE = (("M8", "M11"), ("M8", "M13"), ("M8", "M14"), ("M13", "M14"))
REPS = 2000


def stable(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def rng(key):
    return np.random.default_rng(int(stable(key)[:16], 16))


def write_csv(path, rows, columns):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                     encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def scope(row):
    return row.get("train_scope") or row.get("scope") or "unspecified"


def train_size(row):
    for key in ("n_train", "train_size", "train_n"):
        if row.get(key):
            return int(float(row[key]))
    return None


def select_pair(index, left, right):
    options = itertools.product(index[left], index[right])

    def priority(pair):
        a, b = pair
        n, m = train_size(a), train_size(b)
        equal_size = n is not None and n == m
        known_mismatch = n is not None and m is not None and n != m
        same_scope = scope(a) == scope(b) and scope(a) != "unspecified"
        return (known_mismatch, not equal_size, not same_scope,
                scope(a) != "full", a["experiment_id"], b["experiment_id"])

    return min(options, key=priority, default=None)


def read_predictions(root, meta):
    records = {}
    seen = set()
    path = root / (meta["experiment_id"] + ".jsonl")
    if meta.get("prediction_hash") and fingerprint(path) != meta["prediction_hash"]:
        raise ValueError(f"Prediction file differs from official table: {path}")
    for row in json_rows(path):
        sid = str(row["sample_id"])
        y, pred, score = row["label"], row["prediction"], row["score"]
        if sid in seen or y not in (0, 1, None) or pred not in (0, 1) or not np.isfinite(score):
            raise ValueError(f"Invalid or repeated prediction {meta['experiment_id']}/{sid}")
        seen.add(sid)
        if y is not None:
            records[sid] = (y, pred, row["title"], float(score))
    if not records:
        raise ValueError(f"Empty predictions for {meta['experiment_id']}")
    return records


def f1(tp, fp, fn):
    denominator = np.asarray(2 * tp + fp + fn, dtype=float)
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator),
                     where=denominator != 0)


def summarize(y, prediction, wrong):
    if wrong != 1:
        raise ValueError("Wrong-title label must be 1")
    computed = classification_metrics(y, prediction, prediction)
    return {key: computed[key] for key in ("accuracy", "wrong_f1", "macro_f1")}


def aligned(record_a, record_b):
    if record_a.keys() != record_b.keys():
        raise ValueError("Compared models have different sample ID sets")
    ids = sorted(record_a)
    if not ids:
        raise ValueError("Compared models have no common prediction IDs")
    if any((record_a[i][0], record_a[i][2]) != (record_b[i][0], record_b[i][2])
           for i in ids):
        raise ValueError("A shared ID has inconsistent labels or title text")
    return (ids, np.array([record_a[i][0] for i in ids]),
            np.array([record_a[i][1] for i in ids]),
            np.array([record_b[i][1] for i in ids]))


def bootstrap(y, a, b, wrong, key):
    """Draw joint prediction categories within each true-label stratum.

    This multinomial sampling is exactly equivalent to drawing paired sample
    indices with replacement. Both models always receive the same sampled IDs.
    """
    generator = rng(key)
    joint = 2 * (a == wrong).astype(int) + (b == wrong).astype(int)
    recalled = []
    for label in (1 - wrong, wrong):
        counts = np.bincount(joint[y == label], minlength=4)
        if not counts.sum():
            raise ValueError("Both ground-truth classes are required for stratification")
        draws = generator.multinomial(counts.sum(), counts / counts.sum(), size=REPS)
        recalled.append((draws[:, 2] + draws[:, 3], draws[:, 1] + draws[:, 3]))
    total_wrong = int(np.sum(y == wrong))
    return [f1(tp, fp, total_wrong - tp) for fp, tp in zip(*recalled)]


def ci(draws):
    return tuple(map(float, np.quantile(draws, (0.025, 0.975))))


RULES = {
    "at_most_three_tokens": lambda t: len(t.split()) <= 3,
    "starts_lowercase": lambda t: bool(re.match(r"\s*[a-z]", t)),
    "ends_connector": lambda t: bool(re.search(
        r"\b(of|for|the|with|an?|and|or|to|in|by|from)\s*[.:;,-]?$", t, re.I)),
    "contains_citation_or_url": lambda t: bool(re.search(
        r"https?://|www\.|10\.\d{4,9}/|\bet al\b|\b(?:vol|pp)\.", t, re.I)),
    "contains_replacement_or_control": lambda t: "\ufffd" in t or any(
        unicodedata.category(c) == "Cc" for c in t),
    "unbalanced_brackets": lambda t: any(t.count(a) != t.count(b)
                                         for a, b in [("(", ")"), ("[", "]")]),
    "contains_digit": lambda t: any(c.isdigit() for c in t),
    "contains_non_ascii": lambda t: not t.isascii(),
}


def tags(title):
    return [key for key, rule in RULES.items() if rule(title)] or ["no_rule_triggered"]


def case_rows(ids, records, label, relation, left, right="", other=None, k=5):
    # Scores are signed monotone margins, not probabilities. Rank within each model.
    if relation == "largest_error_margin":
        selected = sorted(ids, key=lambda sid: (-abs(records[sid][3]), sid))
    else:
        selected = sorted(ids, key=lambda x: (stable(f"cases42/{x}"), x))
    for sid in selected[:k]:
        y, p, title, score = records[sid]
        auxiliary = other[sid] if other is not None else None
        yield dict(sample_id=sid, title=title, label=y, error_type=label,
                   relation=relation, left=left, right=right, left_prediction=p,
                   right_prediction=auxiliary[1] if auxiliary else "",
                   left_score=score, right_score=auxiliary[3] if auxiliary else "",
                   heuristic_tags="|".join(tags(title)))


def perturbations():
    return (
        ("surround_spaces", True, lambda t: "  " + t + "  "),
        ("internal_linebreak", True, lambda t: re.sub(r"[ \t]+", "\n", t, count=1)),
        ("casefold", False, lambda t: t.casefold()),
        ("append_punctuation", False, lambda t:t+" ..."),
        ("nfc", True, lambda t: unicodedata.normalize("NFC", t)),
        ("ocr_first_confusable", False, lambda t: re.sub(
            r"[OoIl]", lambda m: {"O": "0", "o": "0", "I": "1", "l": "1"}[m[0]],
            t, count=1)),
        ("drop_final_third_tokens", False, lambda t: re.sub(
            r"\S+(?:\s+\S+){%d}\s*$" % max(0, len(t.split()) // 3 - 1), "", t
        ).rstrip() if len(t.split()) >= 3 else t),
    )


def fixed_validation(path, per_class):
    groups = [[], []]
    seen = set()
    for row in json_rows(path):
        sid = str(row["id"] if "id" in row else row["sample_id"])
        label = row["label"]
        if sid in seen or label not in (0, 1):
            raise ValueError(f"Duplicate validation ID or unknown label: {sid}")
        seen.add(sid)
        groups[label].append((stable("validation42/" + sid), sid, row["title"]))
    if not all(groups):
        raise ValueError("Validation is missing a class")
    selected = [(sid, title, y) for y, group in enumerate(groups)
                for _, sid, title in sorted(group)[:per_class]]
    return selected


def perturbation_records(meta, sample, loader):
    exp = meta["experiment_id"]
    model = loader(exp)
    titles = [r[1] for r in sample]

    def predict(texts):
        result = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            labels, scores = model.predict_scores(batch)
            if len(labels) != len(batch) or not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
                raise ValueError(f"Unexpected inference result for {exp}")
            result.extend((int(p), float(s)) for p, s in zip(labels, scores, strict=True))
        return result

    baseline = predict(titles)
    for name, preserving, change in perturbations():
        changed = [change(title) for title in titles]
        affected = [i for i, title in enumerate(changed) if title != titles[i]]
        perturbed = baseline.copy()
        for i, result in zip(affected, predict([changed[i] for i in affected]), strict=True):
            perturbed[i] = result
        for i, (sid, title, label) in enumerate(sample):
            yield dict(experiment_id=exp, split="validation", sample_id=sid, title=title,
                       label=label, perturbation=name, perturbed_title=changed[i],
                       changed=title != changed[i], label_assumption="preserved" if preserving else "uncertain",
                       perturbed_label=label if preserving else None, baseline_prediction=baseline[i][0],
                       baseline_score=baseline[i][1], perturbed_prediction=perturbed[i][0],
                       perturbed_score=perturbed[i][1])


def summarize_perturbations(path):
    grouped = defaultdict(list)
    for record in json_rows(path):
        grouped[record["perturbation"]].append(record)
    for name, records in grouped.items():
        selected = [r for r in records if r["changed"]]
        before = np.array([r["baseline_prediction"] for r in selected])
        after = np.array([r["perturbed_prediction"] for r in selected])
        flips = int(np.count_nonzero(before != after))
        ids = [r["sample_id"] for r in records]
        row = dict(experiment_id=records[0]["experiment_id"], split="validation",
                   sample_id_digest=stable(json.dumps(ids, ensure_ascii=False)),
                   perturbation=name, label_assumption=records[0]["label_assumption"],
                   n_total=len(records), n_changed=len(selected), flips=flips,
                   flip_rate_changed=flips / len(selected) if selected else "",
                   baseline_wrong_f1="", perturbed_wrong_f1="", baseline_accuracy="",
                   perturbed_accuracy="")
        if selected and row["label_assumption"] == "preserved":
            truth = np.array([r["perturbed_label"] for r in selected])
            for prefix, prediction in (("baseline", before), ("perturbed", after)):
                summary = summarize(truth, prediction, 1)
                for metric in ("wrong_f1", "accuracy"):
                    row[prefix + "_" + metric] = summary[metric]
        yield row


def verify_registered_results(official, freeze_path):
    frozen = json.loads(freeze_path.read_text())
    if (tuple(map(tuple, frozen["comparisons"])) != PRIMARY
            or frozen["bootstrap_reps"] != REPS or frozen["endpoint"] != "wrong_f1"):
        raise ValueError("Current statistical plan differs from the frozen comparisons or endpoint")
    freeze_hash = fingerprint(freeze_path)
    if {r["experiment_id"] for r in official} != set(frozen["experiments"]):
        raise ValueError("Official metrics do not contain exactly the frozen experiments")
    for row in official:
        entry = frozen["experiments"][row["experiment_id"]]
        if (row["freeze_hash"] != freeze_hash or row["model_id"] != entry["model_id"]
                or int(row["seed"]) != entry["seed"]):
            raise ValueError("Official metrics differ from frozen experiment identities")


def run(root, validation, wrong, per_class, loader, freeze_path):
    metrics, preds = root / "metrics", root / "predictions"
    with (metrics / "official.csv").open(encoding="utf-8-sig", newline="") as stream:
        official = list(csv.DictReader(stream))
    if len({r["experiment_id"] for r in official}) != len(official):
        raise ValueError("official.csv must contain one row per experiment")
    verify_registered_results(official, freeze_path)
    index, grouped = defaultdict(list), defaultdict(dict)
    intervals, paired, cases, errors, seeds, robust = [], [], [], [], [], []
    for meta in official:
        model, exp, seed = meta["model_id"], meta["experiment_id"], int(meta["seed"])
        records = read_predictions(preds, meta)
        y = np.array([r[0] for r in records.values()])
        p = np.array([r[1] for r in records.values()])
        summary = summarize(y, p, wrong)
        group = grouped[model, scope(meta), train_size(meta)]
        if seed in group:
            raise ValueError(f"Ambiguous seed aggregation for {model}/{scope(meta)}/{seed}")
        group[seed] = summary
        if seed != 42:
            continue
        index[model].append(meta)
        lo, hi = ci(bootstrap(y, p, p, wrong, exp)[0])
        intervals.append(dict(experiment_id=exp, train_scope=scope(meta), n=len(y),
                              metric="wrong_f1", value=summary["wrong_f1"], lo95=lo,
                              hi95=hi, bootstrap_reps=REPS, wrong_label=wrong))
        counts = defaultdict(lambda: [0, 0])
        for actual in (wrong, 1 - wrong):
            kind = "FN_wrong" if actual == wrong else "FP_wrong"
            subset = []
            for sid, (label, prediction, title, _) in records.items():
                if label == actual:
                    for tag in tags(title):
                        counts[kind, tag][0] += 1
                        counts[kind, tag][1] += int(label != prediction)
                    if label != prediction:
                        subset.append(sid)
            cases.extend(case_rows(subset, records, kind, "model_error", exp))
            cases.extend(case_rows(subset, records, kind, "largest_error_margin", exp))
        for (kind, tag), (total, count) in sorted(counts.items()):
            errors.append(dict(experiment_id=exp, error_type=kind, heuristic_tag=tag,
                               eligible_titles=total, errors=count, error_rate=count / total))

    for (model, scope_name, n_train), group in sorted(grouped.items(), key=str):
        for metric in ("accuracy", "macro_f1", "wrong_f1"):
            values = [g[metric] for g in group.values()]
            seeds.append(dict(model_id=model, train_scope=scope_name, n_train=n_train,
                              metric=metric, seed_list="|".join(map(str, sorted(group))),
                              n_seeds=len(values), mean=float(np.mean(values)),
                              sample_sd=float(np.std(values, ddof=1)) if len(values) > 1 else ""))

    for left, right in PRIMARY + DESCRIPTIVE:
        selected = select_pair(index, left, right)
        row = dict(left_model=left, right_model=right,
                   family="primary" if (left, right) in PRIMARY else "descriptive",
                   status="missing_seed42_model", wrong_label=wrong)
        if selected is None:
            paired.append(row)
            continue
        a, b = selected
        ea, eb = a["experiment_id"], b["experiment_id"]
        ra, rb = read_predictions(preds, a), read_predictions(preds, b)
        ids, y, pa, pb = aligned(ra, rb)
        sa, sb = bootstrap(y, pa, pb, wrong, (ea, eb))
        lo, hi = ci(sb - sa)
        correct_a, correct_b = pa == y, pb == y
        wins_a = int(np.sum(correct_a & ~correct_b))
        wins_b = int(np.sum(correct_b & ~correct_a))
        changes = wins_a + wins_b
        row.update(status="computed", left=ea, right=eb, left_scope=scope(a),
                   right_scope=scope(b), left_train_n=train_size(a), right_train_n=train_size(b),
                   n_common=len(ids), n_left=len(ra), n_right=len(rb),
                   delta_wrong_f1=summarize(y, pb, wrong)["wrong_f1"] -
                                 summarize(y, pa, wrong)["wrong_f1"],
                   delta_lo95=lo, delta_hi95=hi, left_only_correct=wins_a,
                   right_only_correct=wins_b, both_wrong=int(np.sum(~correct_a & ~correct_b)),
                   mcnemar_p=(binomtest(wins_a, changes, .5).pvalue if changes else 1.0))
        paired.append(row)
        for relation, mask in (("both_wrong", ~correct_a & ~correct_b),
                               ("only_left_wrong", ~correct_a & correct_b),
                               ("only_right_wrong", correct_a & ~correct_b)):
            for actual in (wrong, 1 - wrong):
                selected_ids = [sid for sid, keep in zip(ids, mask & (y == actual)) if keep]
                kind = "FN_wrong" if actual == wrong else "FP_wrong"
                cases.extend(case_rows(selected_ids, ra, kind, relation, ea, eb, rb))
    # Unavailable primary hypotheses keep their reserved family slots (implicit p=1).
    tested = sorted((r for r in paired if r["family"] == "primary"
                     and r["status"] == "computed"), key=lambda r: r["mcnemar_p"])
    adjusted = 0.0
    for rank, row in enumerate(tested):
        adjusted = max(adjusted, min(1.0, (len(PRIMARY) - rank) * row["mcnemar_p"]))
        row["holm_p"] = adjusted

    write_csv(metrics / "paired.csv", paired,
              "left_model right_model family status wrong_label left right left_scope right_scope "
              "left_train_n right_train_n n_common n_left n_right delta_wrong_f1 delta_lo95 "
              "delta_hi95 left_only_correct right_only_correct both_wrong mcnemar_p holm_p".split())
    write_csv(metrics / "intervals.csv", intervals,
              "experiment_id train_scope n metric value lo95 hi95 bootstrap_reps wrong_label".split())
    write_csv(metrics / "seeds.csv", seeds,
              "model_id train_scope n_train metric seed_list n_seeds mean sample_sd".split())
    write_csv(metrics / "errors.csv", errors,
              "experiment_id error_type heuristic_tag eligible_titles errors error_rate".split())
    write_csv(metrics / "cases.csv", cases,
              "sample_id title label error_type relation left right left_prediction right_prediction "
              "left_score right_score heuristic_tags".split())
    data = fixed_validation(validation, per_class)
    perturbation_dir = preds / "robustness"
    perturbation_dir.mkdir(exist_ok=True)
    for models in index.values():
        for meta in models:
            path = perturbation_dir / (meta["experiment_id"] + ".jsonl")
            write_rows(path, perturbation_records(meta, data, loader))
            robust.extend(summarize_perturbations(path))
    write_csv(metrics / "robustness.csv", robust,
              "experiment_id split sample_id_digest perturbation label_assumption n_total n_changed "
              "flips flip_rate_changed baseline_wrong_f1 perturbed_wrong_f1 baseline_accuracy "
              "perturbed_accuracy".split())


def main():
    from . import registry

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/validation.jsonl"))
    parser.add_argument("--wrong-label", required=True, type=int, choices=(1,))
    parser.add_argument("--per-class", type=int, default=128)
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen.json"))
    args = parser.parse_args()
    if args.per_class <= 0:
        parser.error("--per-class must be positive")
    run(args.root, args.validation, args.wrong_label, args.per_class, registry.load, args.freeze)


if __name__ == "__main__":
    main()
