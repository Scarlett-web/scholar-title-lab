"""Exploratory word-level MultinomialNB search on training and validation data.

From the project root, run:
    python -m scripts.search_nb --wrong-label 1

Use the dataset's documented label for incorrect titles. The default budgets
are 20,000 training titles and 5,000 validation titles. The output contains
one row per predeclared configuration. No model checkpoint is modified.
"""

import argparse
import csv
import hashlib
import heapq
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import log_loss, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight

from scholar_title.classic import HandNB


BASE = {
    "ngram_range": (1, 1),
    "min_df": 1,
    "max_df": 1.0,
    "max_features": 50_000,
    "stop_words": None,
    "lowercase": True,
    "class_weight": "uniform",
    "alpha": 1.0,
}

TRIALS = [
    ("baseline", {}),
    ("word_unigram_bigram", {"ngram_range": (1, 2)}),
    ("word_bigram_only", {"ngram_range": (2, 2)}),
    ("min_df_2", {"min_df": 2}),
    ("min_df_5", {"min_df": 5}),
    ("max_df_0.20", {"max_df": 0.20}),
    ("max_features_10000", {"max_features": 10_000}),
    ("uncapped_vocabulary", {"max_features": None}),
    ("english_stop_words", {"stop_words": "english"}),
    ("preserve_case", {"lowercase": False}),
    ("balanced_class_weights", {"class_weight": "balanced"}),
    ("wrong_class_weight_2", {"class_weight": "double_wrong"}),
    ("alpha_0.1", {"alpha": 0.1}),
    ("alpha_0.5", {"alpha": 0.5}),
    ("alpha_2", {"alpha": 2.0}),
]


def stratified_sample(path, budget, seed, split):
    """Select the lowest hash ranks per class, with proportional class quotas."""
    if budget < 2:
        raise ValueError("Each sample budget must be at least two")
    counts = [0, 0]
    heaps = [[], []]
    file_hash = hashlib.sha256()
    with path.open("rb") as source:
        for line in source:
            file_hash.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            label = row["label"]
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"Unexpected label {label} in {path}")
            sid = str(row["id"] if "id" in row else row["sample_id"])
            token = f"{seed}\0{split}\0{sid}".encode("utf-8")
            rank = int.from_bytes(hashlib.sha256(token).digest()[:16], "big")
            item = (-rank, sid, row["title"])
            counts[label] += 1
            heap = heaps[label]
            if len(heap) < budget:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    if not all(counts):
        raise ValueError(f"Both labels are required in {path}")
    n = min(budget, sum(counts))
    lower = max(1, n - counts[0])
    upper = min(counts[1], n - 1)
    n_one = min(upper, max(lower, round(n * counts[1] / sum(counts))))
    samples = []
    for label, quota in enumerate((n - n_one, n_one)):
        for neg_rank, sid, title in heapq.nlargest(quota, heaps[label]):
            samples.append((-neg_rank, sid, title, label))
    samples.sort()
    ids = [r[1] for r in samples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Repeated ID in selected {split} sample")
    sample_hash = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()
    info = {
        f"{split}_file_sha256": file_hash.hexdigest(),
        f"{split}_ids_sha256": sample_hash,
        f"{split}_n": n,
        f"{split}_label0": n - n_one,
        f"{split}_label1": n_one,
    }
    return [r[2] for r in samples], np.array([r[3] for r in samples]), set(ids), info


def representations(train, val, config):
    vec = CountVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        **{k: config[k] for k in BASE if k not in ("alpha", "class_weight")},
    )
    train_x = vec.fit_transform(train)
    val_x = vec.transform(val)
    analyzer = vec.build_analyzer()
    candidate_terms = sum(len(analyzer(t)) for t in val)
    in_vocab_terms = int(val_x.sum())
    oov_terms = candidate_terms - in_vocab_terms
    empty = int((val_x.getnnz(axis=1) == 0).sum())
    coverage = {
        "vocab_size": len(vec.vocabulary_),
        "validation_candidate_term_occurrences": candidate_terms,
        "validation_oov_term_occurrences": oov_terms,
        "validation_oov_term_rate": oov_terms / candidate_terms if candidate_terms else "",
        "validation_empty_vectors": empty,
        "validation_empty_vector_rate": empty / len(val),
    }
    return train_x, val_x, coverage


def get_weights(y, mode, wrong):
    if mode == "uniform":
        return None
    if mode == "balanced":
        return compute_sample_weight("balanced", y)
    if mode == "double_wrong":
        return np.where(y == wrong, 2.0, 1.0)
    raise ValueError(f"Unknown weight policy {mode}")


def check_parity(train_x, y, val_x, reference, alpha):
    handwritten = HandNB(alpha=alpha).fit(train_x, y)
    joint = handwritten.joint(val_x)
    logs = joint - logsumexp(joint, axis=1, keepdims=True)
    expected = reference.predict_log_proba(val_x)
    pred = handwritten.predict(val_x)
    expected_pred = reference.predict(val_x)
    np.testing.assert_array_equal(handwritten.classes_, reference.classes_)
    np.testing.assert_allclose(logs, expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_array_equal(pred, expected_pred)
    return {
        "parity_validation_n": len(pred),
        "parity_label_disagreements": int(np.sum(pred != expected_pred)),
        "parity_max_abs_log_probability_error": float(np.max(np.abs(logs - expected))),
        "parity_max_abs_probability_error": float(np.max(np.abs(np.exp(logs) - np.exp(expected)))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/validation.jsonl"))
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument("--validation-size", type=int, default=5_000)
    parser.add_argument("--wrong-label", choices=(1,), type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/metrics/nb_search.csv"))
    args = parser.parse_args()

    train, y, train_ids, train_info = stratified_sample(
        args.train, args.train_size, args.seed, "train"
    )
    val, truth, val_ids, val_info = stratified_sample(
        args.validation, args.validation_size, args.seed, "validation"
    )
    if train_ids & val_ids:
        raise ValueError("The training and validation samples have common IDs")

    rows = []
    base_matrices = representations(train, val, BASE)
    for name, override in TRIALS:
        config = {**BASE, **override}
        if set(override) <= {"alpha", "class_weight"}:
            train_x, val_x, coverage = base_matrices
        else:
            train_x, val_x, coverage = representations(train, val, config)
        weights = get_weights(y, config["class_weight"], args.wrong_label)
        model = MultinomialNB(alpha=config["alpha"]).fit(train_x, y, sample_weight=weights)
        predictions = model.predict(val_x)
        probabilities = model.predict_proba(val_x)
        tn, fp, fn, tp = confusion_matrix(
            truth == args.wrong_label, predictions == args.wrong_label, labels=[False, True]
        ).ravel()
        result = {
            "trial": name, "changed_parameter": next(iter(override), "baseline"),
            "evaluation_split": "validation", "seed": args.seed, "wrong_label": args.wrong_label,
            **config, **train_info, **val_info, **coverage,
            "weight_label0": float(weights[y == 0][0]) if weights is not None else 1.0,
            "weight_label1": float(weights[y == 1][0]) if weights is not None else 1.0,
            "accuracy": accuracy_score(truth, predictions),
            "macro_f1": f1_score(truth, predictions, average="macro", zero_division=0),
            "wrong_precision": precision_score(truth, predictions, pos_label=args.wrong_label,
                                              zero_division=0),
            "wrong_recall": recall_score(truth, predictions, pos_label=args.wrong_label,
                                        zero_division=0),
            "wrong_f1": f1_score(truth, predictions, pos_label=args.wrong_label, zero_division=0),
            "log_loss": log_loss(truth, probabilities, labels=[0, 1]),
            "wrong_tp": tp, "wrong_fp": fp, "wrong_fn": fn, "wrong_tn": tn,
        }
        if name == "baseline":
            result.update(check_parity(train_x, y, val_x, model, config["alpha"]))
        rows.append(result)
        print(f"{name:24s} validation wrong F1 {result['wrong_f1']:.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.out.parent, delete=False,
                                     encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(args.out)


if __name__ == "__main__":
    main()
