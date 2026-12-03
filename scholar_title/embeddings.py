"""Build paired t-SNE views after the frozen evaluation.

Official dots reuse the exact saved prediction for their sample ID. Training dots
use the same selected pipeline. Classifier inputs and layer vectors are projected
without labels, using shared IDs, random seeds, and reduction parameters.
"""

import argparse
import csv
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import sparse
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import registry
from .analysis import read_predictions


MODELS = ("M2", "M3", "M6", "M8", "M9", "M11", "M12", "M13", "M14")
LAYER_MODELS = ("M9", "M11")
LAYERS = tuple(range(1, 13))
FIELDS = (
    "x", "y", "split", "id", "title", "label", "prediction", "score",
    "correct", "model_id", "experiment_id",
)
COLORS = {True: "#21834a", False: "#c73635"}
MARKERS = {"test": "o", "train": "^"}


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, lambda p: p.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8",
    ))


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_runs(path, full_column=None, full_value="full"):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        rows = list(reader)
    required = {"model_id", "experiment_id", "seed"}
    if not required.issubset(columns):
        raise ValueError(f"{path} is missing {sorted(required - columns)}")
    if full_column and full_column not in columns:
        raise ValueError(f"Full-run column {full_column!r} absent from {path}")
    rows = [r for r in rows if r["model_id"] in MODELS and float(r["seed"]) == 42]
    if not full_column:
        for column in ("train_scope", "budget", "training_budget", "data_budget", "variant", "stage", "regime"):
            if column in columns and any(str(r[column]).strip().lower() == "full" for r in rows):
                full_column = column
                break
    if full_column:
        rows = [r for r in rows if str(r[full_column]).strip().casefold()
                == str(full_value).strip().casefold()]
    runs = {}
    for model in MODELS:
        matches = [r for r in rows if r["model_id"] == model]
        ids = {r["experiment_id"] for r in matches}
        if len(ids) != 1 or not next(iter(ids), ""):
            raise ValueError(
                f"{model} has {len(ids)} selected experiment IDs {sorted(ids)}. "
                "Set --full-column and --full-value to the official full-run discriminator."
            )
        experiment_id = next(iter(ids))
        thresholds = {
            float(r[c]) for r in matches for c in ("decision_threshold", "threshold")
            if c in r and r[c] is not None and r[c].strip()
        }
        if len(thresholds) > 1 or any(not np.isfinite(x) for x in thresholds):
            raise ValueError(f"Conflicting or nonfinite thresholds for {experiment_id}")
        if len(matches) != 1:
            raise ValueError(f"Duplicated official result for {experiment_id}")
        runs[model] = matches[0]
    return runs


def sample_rows(path, split, amount, rng):
    with path.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(row["label"] not in (0, 1, None) for row in rows):
        raise ValueError(f"Unknown label in {path}")
    rows = [row for row in rows if row["label"] is not None and row["title"].strip()]
    rows.sort(key=lambda r: str(r["id"]))
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Repeated IDs in {path}")
    if len(rows) < amount:
        raise ValueError(f"{path} has {len(rows)} nonempty titles. Requested {amount}.")
    selected = []
    for i in rng.choice(len(rows), size=amount, replace=False):
        row = rows[int(i)]
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Unexpected label for {split} ID {row['id']}")
        selected.append({"split": split, "id": row["id"], "title": row["title"], "label": label})
    return selected


def prediction_rows(adapter, samples, meta, official_predictions):
    saved = read_predictions(official_predictions, meta)
    training = [r["title"] for r in samples if r["split"] == "train"]
    labels, scores = adapter.predict_scores(training)
    if not (len(labels) == len(scores) == len(training)) or not np.isfinite(scores).all():
        raise ValueError("Invalid training projection annotation scores")
    predicted = iter(zip(labels, scores, strict=True))
    observations = []
    for row in samples:
        if row["split"] == "test":
            y, pred, title, score = saved[str(row["id"])]
            if (y, title) != (row["label"], row["title"]):
                raise ValueError(f"Projection annotation disagrees with official sample {row['id']}")
        else:
            pred, score = next(predicted)
        observations.append({**row, "prediction": int(pred), "score": float(score),
                             "correct": row["label"] == int(pred), "model_id": meta["model_id"],
                             "experiment_id": meta["experiment_id"]})
    return observations


def project(matrix, seed):
    if sparse.issparse(matrix):
        matrix = matrix.tocsr().astype(np.float32)
        values = matrix.data
    else:
        matrix = np.asarray(matrix, dtype=np.float32)
        values = matrix
    if matrix.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite sample-by-feature matrix")
    n, dim = matrix.shape
    if n < 4 or dim < 1:
        raise ValueError(f"Insufficient features for t-SNE: {matrix.shape}")

    components = min(50, n - 1, dim)
    reducer_kind = "none"
    variance = None
    if dim > components:
        if sparse.issparse(matrix):
            reducer = TruncatedSVD(n_components=components, n_iter=7, random_state=seed)
            reducer_kind = "TruncatedSVD(randomized,n_iter=7)"
        else:
            reducer = PCA(n_components=components, svd_solver="randomized",
                          iterated_power=7, random_state=seed)
            reducer_kind = "PCA(randomized,iterated_power=7)"
        reduced = reducer.fit_transform(matrix)
        explained = float(reducer.explained_variance_ratio_.sum())
        variance = explained if np.isfinite(explained) else None
    else:
        reduced = matrix.toarray() if sparse.issparse(matrix) else matrix
    reduced = np.ascontiguousarray(reduced, dtype=np.float32)
    if not np.isfinite(reduced).all() or np.all(reduced == reduced[0]):
        raise ValueError("All feature rows are identical or projection produced nonfinite values")

    # Random initialization also supports models with a single classifier input.
    config = dict(n_components=2, perplexity=min(30., (n - 1) / 3),
                  early_exaggeration=12., learning_rate="auto", init="random",
                  metric="euclidean", method="barnes_hut", angle=.5, random_state=seed,
                  n_jobs=1)
    iteration_arg = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
    config[iteration_arg] = 1000
    solver = TSNE(**config)
    coords = solver.fit_transform(reduced)
    if not np.isfinite(coords).all():
        raise ValueError("t-SNE produced nonfinite coordinates")
    metadata = {"rows": n, "original_dimensions": dim, "reduced_dimensions": reduced.shape[1],
                "reducer": reducer_kind, "reducer_seed": seed, "explained_variance": variance,
                "tsne": config, "completed_iteration_index": int(solver.n_iter_),
                "kl_divergence": float(solver.kl_divergence_)}
    return coords, metadata


def align(coords, reference):
    source = coords.astype(np.float64)
    target = reference.astype(np.float64)
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    rotation, _ = orthogonal_procrustes(source - source_mean, target - target_mean)
    result = (source - source_mean) @ rotation + target_mean
    return result, {"reference": "M9_layer_12", "source_center": source_mean.tolist(),
                    "target_center": target_mean.tolist(), "rotation": rotation.tolist(),
                    "scaling": 1.0}


def coordinate_csv(path, coords, rows):
    def write(p):
        with p.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for (x, y), row in zip(coords, rows, strict=True):
                writer.writerow({**row, "x": float(x), "y": float(y)})
    atomic(path, write)


def figure(out, stem, panels, *, cols, title, common_bounds=False):
    count = len(panels)
    nrows = (count + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.1 * cols, 3.0 * nrows + .65),
                             squeeze=False, sharex=common_bounds, sharey=common_bounds)
    try:
        for ax, (name, xy, rows) in zip(axes.flat, panels):
            split = np.asarray([r["split"] for r in rows])
            correct = np.asarray([r["label"] == 0 for r in rows], dtype=bool)
            # Draw the wrong-title class last for visibility.
            for ok in (True, False):
                for source in ("train", "test"):
                    mask = (correct == ok) & (split == source)
                    if mask.any():
                        ax.scatter(xy[mask, 0], xy[mask, 1], s=11 if ok else 17,
                                   c=COLORS[ok], marker=MARKERS[source],
                                   alpha=.52 if ok else .86, linewidths=0)
            ax.set_title(name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="box")
            for side in ax.spines.values():
                side.set_color("#d8dcda")
        for ax in list(axes.flat)[count:]:
            ax.set_visible(False)
        if common_bounds:
            joined = np.concatenate([coords for _, coords, _ in panels])
            low, high = joined.min(axis=0), joined.max(axis=0)
            pad = np.maximum((high - low) * .04, 1e-5)
            axes[0, 0].set_xlim(low[0] - pad[0], high[0] + pad[0])
            axes[0, 0].set_ylim(low[1] - pad[1], high[1] + pad[1])
        handles = [Line2D([], [], linestyle="", marker="o", color=color, label=label)
                   for label, color in (("Correct title", COLORS[True]), ("Wrong title", COLORS[False]))]
        splits = {r["split"] for _, _, rows in panels for r in rows}
        if len(splits) > 1:
            handles.extend(Line2D([], [], linestyle="", marker=MARKERS[s], color="#626969",
                                  label=s.capitalize()) for s in ("test", "train"))
        fig.suptitle(title, fontsize=14, y=.994)
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        fig.tight_layout(rect=(0, .045, 1, .965))
        for ext in ("png", "svg"):
            atomic(out / f"{stem}.{ext}", lambda p: fig.savefig(
                p, format=ext, dpi=180, bbox_inches="tight", facecolor="white",
            ))
    finally:
        plt.close(fig)


def generate(official, train, test, out, seed=42, full_column=None, full_value="full"):
    runs = choose_runs(official, full_column, full_value)
    generators = np.random.SeedSequence(seed).spawn(2)
    test_rows = sample_rows(test, "test", 384, np.random.default_rng(generators[0]))
    train_rows = sample_rows(train, "train", 192, np.random.default_rng(generators[1]))
    rows = test_rows + train_rows
    ntest = len(test_rows)
    titles = [r["title"] for r in rows]
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_seed": 42, "projection_seed": seed, "sampling_seed": seed,
        "sampling": "lexicographic string ID sort, PCG64 without replacement, "
                    "SeedSequence child 0 test and child 1 train",
        "test_ids": [r["id"] for r in test_rows], "train_ids": [r["id"] for r in train_rows],
        "inputs_sha256": {k: file_hash(p) for k, p in
                          (("official", official), ("train", train), ("test", test))},
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "classifier_embedding": "registry adapter features on raw title",
        "layer_embedding": "encoder hidden_states[layer][:, 0]; final classifier correctness",
        "alignment": "Centered rigid orthogonal Procrustes allowing reflection, "
                     "no scaling. All 24 layer maps align to M9 layer 12 using paired IDs.",
        "runs": {m: {"experiment_id": meta["experiment_id"], "official_threshold": float(meta["threshold"]),
                     "prediction_sha256": meta["prediction_hash"]} for m, meta in runs.items()},
        "annotations": "Exact official per-ID prediction for test, local model inference for train",
        "views": {},
    }
    panels = {"test": [], "joint": []}
    semantic_panels = {}
    layer_coords = {}
    layer_rows = {}
    with threadpool_limits(limits=1):
        for model in MODELS:
            run_meta = runs[model]
            experiment = run_meta["experiment_id"]
            adapter = registry.load(experiment)
            annotated = prediction_rows(adapter, rows, run_meta, official.parent.parent / "predictions")
            matrix = adapter.features(titles)
            if matrix.shape[0] != len(rows):
                raise ValueError(f"{experiment} feature row count differs from sample count")
            for split, count in (("test", ntest), ("joint", len(rows))):
                coords, meta = project(matrix[:count], seed)
                key = f"{model}_{split}"
                csv_path = Path(f"{key}.csv")
                coordinate_csv(out / csv_path, coords, annotated[:count])
                manifest["views"][key] = {**meta, "csv": str(csv_path),
                                          "experiment_id": experiment, "subset": split}
                panels[split].append((model, coords, annotated[:count]))
            if model == "M6":
                from .classic import pooled
                raw_mean = pooled(titles, adapter.raw.vectors_, adapter.raw.idf_, ("mean",))
                for subset, count in (("test", ntest), ("joint", len(rows))):
                    xy, meta = project(raw_mean[:count], seed)
                    key = f"W2V_raw_mean_{subset}"
                    csv_path = Path(f"{key}.csv")
                    coordinate_csv(out/csv_path,xy,annotated[:count])
                    manifest["views"][key] = {**meta,"csv":str(csv_path),"experiment_id":experiment,"subset":subset,
                                                "representation":"unstandardized mean word vector"}
                    semantic_panels[subset]=(f"Raw mean ({raw_mean.shape[1]}d)",xy,annotated[:count])
            del matrix
            if model in LAYER_MODELS:
                raw = adapter.raw
                arrays = raw.embeddings(titles[:ntest], layers=LAYERS, methods=("cls",))
                layer_rows[model] = annotated[:ntest]
                for layer in LAYERS:
                    layer_matrix = arrays[layer, "cls"]
                    if layer_matrix.shape[0] != ntest:
                        raise ValueError(f"{model} layer {layer} returned a different sample count")
                    coords, meta = project(layer_matrix, seed)
                    key = f"{model}_layer_{layer:02d}"
                    manifest["views"][key] = {**meta, "experiment_id": experiment,
                                              "subset": "test", "layer": layer}
                    layer_coords[model, layer] = coords
                del raw, arrays, layer_matrix
            del adapter
            gc.collect()

    for split, title in (("test", "Classifier inputs · 384 test titles"),
                         ("joint", "Classifier inputs · 384 test and 192 training titles")):
        figure(out, f"classifiers_{split}", panels[split], cols=3, title=title)
        lookup = {name:(xy, sample) for name,xy,sample in panels[split]}
        w2v_panels = [semantic_panels[split], ("M6 standardized mean",*lookup["M6"]),
                      ("M8 complete SVM input",*lookup["M8"])]
        figure(out, f"word2vec_{split}", w2v_panels, cols=3, title="Word2Vec semantic space and actual classifier inputs")

    reference = layer_coords["M9", 12]
    aligned_panels = []
    for model in LAYER_MODELS:
        for layer in LAYERS:
            key = f"{model}_layer_{layer:02d}"
            coords, transform = align(layer_coords[model, layer], reference)
            observations = layer_rows[model]
            csv_path = Path(f"{key}.csv")
            coordinate_csv(out / csv_path, coords, observations)
            manifest["views"][key].update(csv=str(csv_path), alignment=transform)
            aligned_panels.append((f"{model} · layer {layer}", coords, observations))
    figure(out, "bert_layers_test", aligned_panels, cols=6, common_bounds=True,
           title="BERT [CLS] across 12 layers · 384 paired test titles")
    write_json(out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=ROOT / "data/processed/train.jsonl")
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/embeddings")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-column")
    parser.add_argument("--full-value", default="full")
    args = parser.parse_args()
    generate(args.official, args.train, args.test, args.out, args.seed,
             args.full_column, args.full_value)


if __name__ == "__main__":
    main()
