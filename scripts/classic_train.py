import argparse
import hashlib
import json
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from scholar_title.decision import binary_labels
from scholar_title.evaluation import metrics as evaluate
from scholar_title.classic import ClassicPredictor, MODELS, POOL, train_vectors


def load(path):
    digest = hashlib.sha256()
    titles, labels, ids = [], [], []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            titles.append(row["title"])
            labels.append(row["label"])
            ids.append(row["id"])
    return titles, binary_labels(labels), ids, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for split in ("train", "validation"):
        parser.add_argument("--" + split, type=Path,
                            default=Path(f"data/processed/{split}.jsonl"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--tag", default="classic")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--dimension", type=int, default=100)
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    train, y, train_ids, train_hash = load(args.train)
    val, truth, val_ids, val_hash = load(args.validation)
    if set(train_ids) & set(val_ids):
        raise ValueError("Training and validation IDs overlap")
    for seed in args.seeds:
        bank = None
        bank_seconds = 0
        for model in args.models:
            exp_id = f"{args.tag}_{model}_s{seed}"
            target = args.runs / exp_id
            if target.exists():
                prev = json.loads((target / "meta.json").read_text())
                if prev["train_sha256"] != train_hash or prev["validation_sha256"] != val_hash or prev["params"]["dimension"] != args.dimension:
                    raise ValueError(f"Run identity changed at {target}")
                continue
            uses_vectors = model in POOL and model != "format_only"
            if uses_vectors and bank is None:
                start = time.monotonic()
                bank = train_vectors(train, seed, args.dimension)
                bank_seconds = time.monotonic() - start
            start = time.monotonic()
            predictor = ClassicPredictor(model, seed, args.dimension).fit(train, y, bank)
            fit_seconds = time.monotonic() - start
            scores = np.concatenate([
                predictor.predict_scores(val[i:i + 2048]) for i in range(0, len(val), 2048)
            ])
            predicted = (scores > 0).astype(int)
            metrics = evaluate(truth, predicted, scores)
            meta = {
                "experiment_id": exp_id, "family": "classic", "model": model,
                "seed": seed, "params": predictor.get_params(), "threshold": 0,
                "train_sha256": train_hash, "validation_sha256": val_hash,
                "train_path": str(args.train), "validation_path": str(args.validation),
                "n_train": len(train), "n_validation": len(val), "validation": metrics,
                "fit_seconds": fit_seconds, "embedding_seconds": bank_seconds if uses_vectors else 0,
                "python": platform.python_version(),
                "versions": {k: version(k) for k in ("numpy", "scikit-learn", "gensim")},
            }
            # Publish only after writing both metadata and the reloadable predictor.
            with tempfile.TemporaryDirectory(dir=args.runs) as tmp:
                completed = Path(tmp) / "complete"
                completed.mkdir()
                joblib.dump(predictor, completed / "model.joblib", compress=3)
                (completed / "meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8",
                )
                np.savez_compressed(completed / "validation.npz", ids=np.asarray(val_ids),
                                    labels=truth, predictions=predicted, scores=scores)
                completed.rename(target)
            print(exp_id, metrics, flush=True)


if __name__ == "__main__":
    main()
