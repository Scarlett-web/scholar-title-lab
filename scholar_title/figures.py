"""Generate the experiment figures with python -m scholar_title.figures."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


CORRECT = "#187750"
WRONG = "#B64544"
BLUE = "#376891"
GRAY = "#68737C"
INK = "#23313B"
LINES = ["#285E84", "#9A5B21", "#7565A5", "#277C7E", "#9B4873"]
# Questions and controls from the experiment design, before any official result.
ABLATIONS = {
    "A · 词与字符": ("M2", "M3", "M4"),
    "B · NB 与 SVM": ("M2", "M5"),
    "C · 词向量池化": ("M6", "max", "min", "M7"),
    "D · TF-IDF 加权词向量": ("M7", "multi_weighted", "multi_format", "M8"),
    "E · Word2Vec 格式特征": ("M7", "multi_format", "multi_weighted", "M8", "format_only"),
    "F · CLS 与 Mean": ("M9", "M10"),
    "G · 冻结与微调 BERT": ("M9", "M10", "M11"),
    "H · BERT 与 SciBERT": ("M10", "M12", "M11", "M13"),
    "I · BERT 格式融合": ("M11", "M14", "M14-no-structure", "M14-frozen", "format_only"),
}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CCD3D8",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def blocks(frame, n):
    for start in range(0, len(frame), n):
        yield 1 + start // n, frame.iloc[start:start + n]


def english(value):
    return str(value).replace("_", " ").replace("-", " ")


def numerical_order(value):
    return tuple(
        (0, int(chunk)) if chunk.isdigit() else (1, chunk.casefold())
        for chunk in re.split(r"(\d+)", str(value)) if chunk
    )


def optional_csv(folder, name):
    path = folder / f"{name}.csv"
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def binary(series):
    encoded = series.astype(str).str.strip().str.lower().map({
        "0": 0, "0.0": 0, "1": 1, "1.0": 1,
        "n": 1, "y": 0, "false": 0, "true": 1,
    })
    if encoded.isna().any():
        raise ValueError(f"Unexpected label values: {series[encoded.isna()].unique()}")
    return encoded.astype(int)


def pct(ax, axis="x"):
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1))


def heat(frame, out, name, title, bounded=True, percent=True):
    """Render fixed-size pages and label missing values explicitly."""
    if frame.empty:
        return
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).any():
        return
    values = numeric.to_numpy(dtype=float)
    vmax = 1 if bounded else max(1, np.nanmax(values))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#F1F3F4")
    for page, rows in blocks(numeric, 14):
        for col_start in range(0, len(rows.columns), 7):
            panel = rows.iloc[:, col_start:col_start + 7]
            fig, ax = plt.subplots(figsize=(
                max(6.2, 2.6 + 1.25 * panel.shape[1]),
                max(2.4, 1.3 + 0.45 * len(panel)),
            ))
            arr = panel.to_numpy(dtype=float)
            ax.imshow(np.ma.masked_invalid(arr), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
            ax.set_xticks(range(panel.shape[1]), [english(x) for x in panel.columns])
            ax.set_yticks(range(len(panel)), [str(x) for x in panel.index])
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=6)
            plt.setp(ax.get_xticklabels(), rotation=22, ha="left", rotation_mode="anchor")
            ax.set_title(title, loc="left", pad=13)
            for r, c in np.ndindex(arr.shape):
                x = arr[r, c]
                text = ("–" if not np.isfinite(x)
                        else f"{x:.1%}" if percent else f"{x:g}")
                ax.text(c, r, text, ha="center", va="center", fontsize=9,
                        color="white" if x > 0.62 * vmax else INK)
            for spine in ax.spines.values():
                spine.set_visible(False)
            suffix = f"_{page:02d}" if len(frame) > 14 else ""
            if len(rows.columns) > 7:
                suffix += f"_cols{1 + col_start // 7}"
            save(fig, out, name + suffix)


def corpus_figures(root, out):
    frames = []
    split_order = ["train", "validation", "test"]
    for split in split_order:
        file = root / "data" / "processed" / f"{split}.jsonl"
        frame = pd.read_json(file, lines=True, dtype=False)
        frames.append(frame[["title", "label"]].assign(split=split))
    data = pd.concat(frames, ignore_index=True)
    data = data.dropna(subset=["label"]).copy()
    data["label"] = binary(data.label)
    text = data.title.fillna("").astype(str)
    data["chars"] = text.str.len()
    data["tokens"] = text.str.split().str.len()
    counts = pd.crosstab(data.split, data.label).reindex(
        index=split_order, columns=[0, 1], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(8, 3))
    bottom = np.zeros(len(counts))
    for label, label_name, color in ((0, "Correct", CORRECT), (1, "Wrong", WRONG)):
        proportions = counts[label] / counts.sum(axis=1)
        ax.barh(counts.index, proportions, left=bottom, color=color, label=label_name)
        for i, (part, value) in enumerate(zip(proportions, counts[label])):
            if part > 0.07:
                ax.text(bottom[i] + part / 2, i, f"{value:,}\n{part:.1%}",
                        ha="center", va="center", color="white", fontsize=9)
        bottom += proportions.to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    pct(ax)
    ax.set_xlabel("Share of titles within split")
    ax.set_title("Class balance by data split", loc="left")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, out, "class_balance")

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), sharey=True)
    for row, (key, label) in enumerate([("chars", "Characters"), ("tokens", "Whitespace tokens")]):
        for col, split in enumerate(split_order):
            ax = axes[row, col]
            for y, name, color in ((0, "Correct", CORRECT), (1, "Wrong", WRONG)):
                lengths = data.loc[(data.split == split) & data.label.eq(y), key]
                if len(lengths):
                    unique, freq = np.unique(lengths.to_numpy(), return_counts=True)
                    ax.step(unique, freq.cumsum() / len(lengths), where="post",
                            color=color, lw=1.8, label=name)
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlabel(label)
            pct(ax, "y")
            ax.grid(axis="y", alpha=0.18)
            if row == 0:
                ax.set_title(split.title())
            if col == 0:
                ax.set_ylabel("At or below length")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Title length distributions")
    save(fig, out, "title_lengths")

    data["Any digit"] = text.str.contains(r"\d", regex=True)
    data["Any punctuation"] = text.map(
        lambda s: any(unicodedata.category(c).startswith("P") for c in s)
    )
    data["Any colon"] = text.str.contains(":", regex=False)
    data["Any parenthesis"] = text.str.contains(r"[()]", regex=True)
    data["Any hyphen or dash"] = text.str.contains(r"[-‐‑‒–—]", regex=True)
    data["Any uppercase letter"] = text.map(lambda s: any(c.isupper() for c in s))
    data["Any non-ASCII character"] = text.str.contains(r"[^\x00-\x7f]")
    data["Control or replacement"] = text.str.contains(r"[\x00-\x1f\x7f-\x9f\ufffd]")
    features = list(data.columns[-8:])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharex=True, sharey=True)
    ys = np.arange(len(features))
    for ax, split in zip(axes, split_order):
        rates = data[data.split.eq(split)].groupby("label")[features].mean()
        for y, offset, name, color in ((0, -0.17, "Correct", CORRECT),
                                       (1, 0.17, "Wrong", WRONG)):
            if y in rates.index:
                ax.barh(ys + offset, rates.loc[y], height=0.31, color=color, label=name)
        ax.set_yticks(ys, features)
        ax.set_xlim(0, 1)
        pct(ax)
        ax.set_title(split.title())
        ax.set_xlabel("Titles with feature")
    axes[0].invert_yaxis()
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.suptitle("Observable text features by title class")
    save(fig, out, "text_features")


def prepare_runs(official):
    runs = official.copy()
    if "seed" in runs:
        runs = runs[pd.to_numeric(runs.seed, errors="coerce").eq(42)].copy()
    runs["experiment_id"] = runs.experiment_id.astype(str)
    runs["model_id"] = runs.model_id.astype(str)
    runs = runs.iloc[sorted(range(len(runs)), key=lambda i: (
        numerical_order(runs.model_id.iloc[i]),
        numerical_order(runs.experiment_id.iloc[i]),
    ))].copy()
    runs["scope"] = runs.train_scope.fillna("unspecified").astype(str)
    runs["label"] = runs["model_id"]
    repeated = runs.duplicated(["scope", "model_id"], keep=False)
    runs.loc[repeated, "label"] = runs.loc[repeated, "experiment_id"]
    runs["main"] = runs.model_id.isin([f"M{i}" for i in range(15)])
    return runs


def model_figures(runs, out):
    metrics = {
        "accuracy": "Accuracy", "wrong_precision": "Wrong prec.",
        "wrong_recall": "Wrong recall", "wrong_f1": "Wrong F1",
        "macro_f1": "Macro F1", "micro_f1": "Micro F1",
    }
    for number, (scope, section) in enumerate(runs.groupby("scope", sort=False), 1):
        main = section[section.main]
        prefix = f"scope{number:02d}"
        heat(main.set_index("label")[list(metrics)].rename(columns=metrics), out,
             f"official_metrics_{prefix}", f"Official test metrics · {scope}")
        rank = {"roc_auc": "ROC AUC", "average_precision": "Avg. precision"}
        heat(main.set_index("label")[list(rank)].rename(columns=rank), out,
             f"ranking_metrics_{prefix}", f"Official ranking metrics · {scope}")

        for page, rows in blocks(main, 6):
            fig, axes = plt.subplots(1 if len(rows) <= 3 else 2, min(3, len(rows)),
                                     figsize=(3.45 * min(3, len(rows)),
                                              3.1 if len(rows) <= 3 else 6.1),
                                     squeeze=False)
            for ax, (_, run) in zip(axes.flat, rows.iterrows()):
                matrix = np.asarray([[run.tn, run.fp], [run.fn, run.tp]], dtype=float)
                totals = matrix.sum(axis=1, keepdims=True)
                fractions = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
                ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
                ax.set_xticks([0, 1], ["Correct", "Wrong"])
                ax.set_yticks([0, 1], ["Correct", "Wrong"])
                for tick, color in zip(ax.get_xticklabels(), [CORRECT, WRONG]):
                    tick.set_color(color)
                for tick, color in zip(ax.get_yticklabels(), [CORRECT, WRONG]):
                    tick.set_color(color)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Observed")
                ax.set_title(str(run.label), fontsize=10)
                for i, j in np.ndindex(2, 2):
                    ax.text(j, i, f"{matrix[i, j]:.0f}\n{fractions[i, j]:.1%}",
                            ha="center", va="center",
                            color="white" if fractions[i, j] > 0.55 else INK)
            for ax in list(axes.flat)[len(rows):]:
                ax.set_axis_off()
            fig.suptitle(f"Official confusion matrices · row percentages · {scope}")
            save(fig, out, f"confusion_{prefix}_{page:02d}")

        for page, rows in blocks(main, 12):
            fig, axes = plt.subplots(1, 3, figsize=(10, max(3.4, 1.5 + len(rows) * 0.36)),
                                     sharey=True)
            for ax, col, title in zip(
                axes, ["train_seconds", "infer_seconds", "throughput"],
                ["Training seconds", "Inference seconds", "Titles per second"],
            ):
                values = pd.to_numeric(rows[col], errors="coerce")
                valid = values.gt(0) & np.isfinite(values)
                ys = np.arange(len(rows))
                ax.scatter(values[valid], ys[valid], color=BLUE, s=37)
                if valid.any():
                    ax.set_xscale("log")
                ax.set_xlabel(f"{title} (log scale)")
                ax.grid(axis="x", alpha=0.2)
                ax.set_yticks(ys, rows.label)
            axes[0].invert_yaxis()
            fig.suptitle(f"Measured computation cost · {scope}")
            save(fig, out, f"cost_{prefix}_{page:02d}")

    for kind, model_ids in (
        ("lexical", ("M2", "M3", "M4", "M5")),
        ("word2vec", ("M6", "max", "min", "M7", "multi_weighted", "multi_format", "M8", "format_only")),
        ("encoders", ("M9", "M10", "M11", "M12", "M13")),
        ("fusion", ABLATIONS["I · BERT 格式融合"]),
    ):
        subset = runs[runs.model_id.isin(model_ids)].copy()
        subset["order"] = subset.model_id.map({m: i for i, m in enumerate(model_ids)})
        subset = subset.sort_values(["scope", "order"])
        subset["display"] = subset.model_id + " · " + subset.scope
        heat(subset.set_index("display")[["wrong_precision", "wrong_recall", "wrong_f1", "macro_f1"]],
             out, f"ablation_{kind}", f"{kind.title()} comparisons · official test · seed 42")


def prediction_figures(root, runs, out):
    for number, (scope, section) in enumerate(
        runs[runs.main].groupby("scope", sort=False), 1
    ):
        loaded = []
        for run in section.itertuples():
            path = root / "results" / "predictions" / f"{run.experiment_id}.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            pred = pd.read_json(path, lines=True, dtype=False)
            pred = pred.dropna(subset=["label"])
            y = binary(pred.label)
            scores = pd.to_numeric(pred.score, errors="raise").to_numpy(dtype=float)
            if len(y.unique()) < 2 or not np.isfinite(scores).all():
                raise ValueError(f"Invalid ROC/PR input in {path}")
            loaded.append((run.label, y, scores))
        for start in range(0, len(loaded), 5):
            fig, (roc, pr) = plt.subplots(1, 2, figsize=(10.7, 4.9))
            roc.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1)
            page_runs = loaded[start:start + 5]
            prevalences = {round(float(y.mean()), 9) for _, y, _ in page_runs}
            if len(prevalences) == 1:
                pr.axhline(prevalences.pop(), color=GRAY, ls=":", lw=1)
            for (label, y, score), color in zip(page_runs, LINES):
                fpr, tpr, _ = roc_curve(y, score)
                prec, rec, _ = precision_recall_curve(y, score)
                auc = roc_auc_score(y, score)
                ap = average_precision_score(y, score)
                roc.plot(fpr, tpr, color=color, lw=1.5, label=f"{label} · {auc:.3f}")
                pr.step(rec, prec, where="post", color=color, lw=1.5,
                        label=f"{label} · {ap:.3f}")
            for ax in (roc, pr):
                ax.set(xlim=(0, 1.01), ylim=(0, 1.02))
                ax.grid(alpha=0.15)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                          ncol=2, fontsize=8)
            roc.set(title="ROC · legend gives AUC", xlabel="False-positive rate",
                    ylabel="True-positive rate")
            pr.set(title="Precision–recall · legend gives AP", xlabel="Wrong recall",
                   ylabel="Wrong precision")
            fig.suptitle(f"Detecting wrong titles · {scope}")
            save(fig, out, f"roc_pr_scope{number:02d}_{1 + start // 5:02d}")


def history_figures(root, out):
    for model in ("M11", "M13"):
        candidates = [root / prefix / model / "42" / "history.json"
                      for prefix in ("runs", "results/runs", "models")]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = next((raw[k] for k in ("history", "epochs", "log_history")
                        if isinstance(raw.get(k), list) and raw[k]
                        and isinstance(raw[k][0], dict)), raw)
        frame = pd.json_normalize(raw) if isinstance(raw, list) else pd.DataFrame(raw)
        frame.columns = [str(c).lower().replace(".", "_") for c in frame.columns]
        epoch = frame.get("epoch", pd.Series(range(1, len(frame) + 1), index=frame.index))
        panels = [
            ("Loss", [c for c in frame if re.fullmatch(
                r"(?:(?:train|training|val|valid|validation|dev|eval)_)?loss", c)]),
            ("Validation performance", [c for c in frame if re.fullmatch(
                r"(?:(?:val|valid|validation|dev|eval)_)?(?:wrong_f1|macro_f1|f1|accuracy)", c)]),
        ]
        panels = [(title, cols) for title, cols in panels if cols]
        if not panels:
            raise ValueError(f"No plottable training-history fields in {path}: {list(frame)}")
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8),
                                 squeeze=False)
        for ax, (title, cols) in zip(axes.flat, panels):
            for c, color in zip(cols, LINES):
                values = pd.to_numeric(frame[c], errors="coerce")
                good = values.notna()
                ax.plot(epoch[good], values[good], marker="o", ms=4, lw=1.6,
                        color=color, label=english(c))
            ax.set(xlabel="Epoch", ylabel=title)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(f"{model} training dynamics · seed 42")
        save(fig, out, f"training_{model.lower()}")


def first_col(frame, names):
    return next((name for name in names if name in frame), None)


def statistical_figures(metrics, out):
    robust = optional_csv(metrics, "robustness")
    if not robust.empty:
        frame = robust.pivot(index="experiment_id", columns="perturbation",
                             values="flip_rate_changed")
        heat(frame, out, "robustness_flips", "Prediction flips among changed titles")

    errors = optional_csv(metrics, "errors")
    if not errors.empty:
        errors = errors.copy()
        errors["share"] = errors.errors / errors.eligible_titles.replace(0, np.nan)
        for i, (direction, group) in enumerate(errors.groupby("error_type"), 1):
            frame = group.pivot_table(index="experiment_id", columns="heuristic_tag",
                                      values="share", aggfunc="first")
            heat(frame, out, f"error_rates_{i:02d}",
                 f"{english(direction)} errors per eligible title · tags may overlap")

    seeds = optional_csv(metrics, "seeds")
    if not seeds.empty:
        seeds = seeds[seeds.n_seeds.gt(1)]
        if "metric" in seeds:
            seeds = seeds[seeds.metric.eq("wrong_f1")]
        model = first_col(seeds, ["model_id", "experiment_id", "model"])
        if model:
            for page, rows in blocks(seeds, 14):
                fig, ax = plt.subplots(figsize=(8, max(2.5, 1.4 + 0.4 * len(rows))))
                ys = np.arange(len(rows))
                ax.scatter(rows["mean"], ys, color=BLUE, zorder=3)
                multiple = rows.sample_sd.notna()
                ax.errorbar(rows.loc[multiple, "mean"], ys[multiple],
                            xerr=rows.loc[multiple, "sample_sd"],
                            fmt="none", ecolor=BLUE, capsize=3)
                ax.set_yticks(ys, rows[model])
                ax.invert_yaxis()
                ax.set_xlabel("Wrong F1 · mean ± one sample standard deviation")
                pct(ax)
                ax.set_title("Variation across training seeds", loc="left")
                ax.grid(axis="x", alpha=0.2)
                save(fig, out, f"seed_variation_{page:02d}")

    intervals = optional_csv(metrics, "intervals")
    if not intervals.empty:
        model = first_col(intervals, ["experiment_id", "model_id", "model"])
        lo = first_col(intervals, ["lo95","lower", "ci_low", "ci_lower", "low", "lower_95", "lo"])
        hi = first_col(intervals, ["hi95","upper", "ci_high", "ci_upper", "high", "upper_95", "hi"])
        center = first_col(intervals, ["estimate", "point", "observed", "value", "score"])
        if model and lo and hi and "metric" in intervals:
            for i, (metric, group) in enumerate(intervals.groupby("metric"), 1):
                for page, rows in blocks(group, 14):
                    fig, ax = plt.subplots(figsize=(8, max(2.5, 1.4 + 0.4 * len(rows))))
                    ys = np.arange(len(rows))
                    ax.hlines(ys, rows[lo], rows[hi], lw=2, color=BLUE)
                    if center:
                        ax.scatter(rows[center], ys, s=24, color=INK, zorder=3)
                    ax.set_yticks(ys, rows[model])
                    ax.invert_yaxis()
                    ax.set_xlabel(english(metric))
                    pct(ax)
                    ax.grid(axis="x", alpha=0.2)
                    ax.set_title(f"Test-sample uncertainty · {english(metric)}", loc="left")
                    save(fig, out, f"intervals_{i:02d}_{page:02d}")

    paired = optional_csv(metrics, "paired")
    if not paired.empty:
        a = first_col(paired, ["left_model","experiment_a", "model_a", "experiment_id_a", "a"])
        b = first_col(paired, ["right_model","experiment_b", "model_b", "experiment_id_b", "b"])
        a_only = first_col(paired, ["left_only_correct","a_only_correct", "only_a_correct", "a_correct_b_wrong",
                                    "a_only", "n10"])
        b_only = first_col(paired, ["right_only_correct","b_only_correct", "only_b_correct", "b_correct_a_wrong",
                                    "b_only", "n01"])
        if a and b and a_only and b_only:
            pairs = paired.drop_duplicates([a, b]).copy()
            pairs["pair"] = pairs[a].astype(str) + " vs " + pairs[b].astype(str)
            for page, rows in blocks(pairs, 12):
                fig, ax = plt.subplots(figsize=(8.5, max(3, 1.4 + 0.47 * len(rows))))
                ys = np.arange(len(rows))
                ax.barh(ys - 0.17, rows[a_only], height=0.31, color=LINES[0],
                        label="Only first model correct")
                ax.barh(ys + 0.17, rows[b_only], height=0.31, color=LINES[1],
                        label="Only second model correct")
                ax.set_yticks(ys, rows.pair)
                ax.invert_yaxis()
                ax.set_xlabel("Paired official-test titles")
                ax.set_title("Disagreements in classification accuracy", loc="left")
                ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.16))
                save(fig, out, f"paired_disagreements_{page:02d}")


def generate(root, score_label=1):
    """Render the official results. Larger scores always favor the wrong-title class."""
    if score_label != 1:
        raise ValueError("Only the project score direction (wrong title = 1) is supported")
    root = Path(root).resolve()
    out = root / "results" / "figures"
    metrics = root / "results" / "metrics"
    out.mkdir(exist_ok=True, parents=True)
    if not (root / "configs" / "frozen.json").is_file():
        raise FileNotFoundError("Official figures require configs/frozen.json")
    runs = prepare_runs(pd.read_csv(metrics / "official.csv"))
    style()
    corpus_figures(root, out)
    model_figures(runs, out)
    prediction_figures(root, runs, out)
    history_figures(root, out)
    statistical_figures(metrics, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--score-label", type=int, choices=[1], default=1,
                        help="Class favored by higher stored prediction scores")
    args = parser.parse_args()
    print(generate(args.root, args.score_label))
