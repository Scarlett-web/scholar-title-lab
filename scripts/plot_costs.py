"""Render the two cost panels with legible, comparable log axes after figure generation."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from scholar_title.figures import BLUE, INK, prepare_runs, save, style


PANELS = (("train_seconds", "Training time", "seconds"),
          ("infer_seconds", "Official-test inference time", "seconds"),
          ("throughput", "Inference throughput", "titles / second"))


def short_number(x):
    if x >= 1e6:
        return f"{x / 1e6:.3g}M"
    if x >= 1e3:
        return f"{x / 1e3:.3g}k"
    return f"{x:.3g}"


def generate(root):
    root = Path(root)
    runs = prepare_runs(pd.read_csv(root / "results/metrics/official.csv"))
    runs = runs[runs.main]
    out = root / "results/figures"
    style()
    for number, (scope, section) in enumerate(runs.groupby("scope", sort=False), 1):
        limits = {}
        for column, _, _ in PANELS:
            values = section[column]
            if not np.isfinite(values).all() or values.le(0).any():
                raise ValueError(f"Log-scale cost panel needs positive finite values for {column}")
            limits[column] = (math.floor(math.log10(values.min())), math.ceil(math.log10(values.max())))
        classic = section.model_id.isin([f"M{i}" for i in range(9)])
        for page, (label, rows) in enumerate(
            (("Classical models", section[classic]), ("Pretrained encoders", section[~classic])), 1
        ):
            if rows.empty:
                continue
            fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12.5, 1.6 + .46 * len(rows)))
            ys = np.arange(len(rows))
            for ax, (column, title, unit) in zip(axes, PANELS):
                ax.set_xscale("log")
                low, high = limits[column]
                step = max(1, math.ceil((high - low) / 3))
                ticks = 10.0 ** np.arange(low, high + 1, step)
                ax.set_xticks(ticks, [short_number(t) for t in ticks])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlim(10 ** (low - .25), 10 ** (high + .55))
                ax.set_title(title, loc="left", fontsize=11)
                ax.set_xlabel(unit + " · log scale")
                ax.set_yticks(ys, rows.model_id)
                ax.grid(axis="x", alpha=.18)
                ax.scatter(rows[column], ys, color=BLUE, s=29, zorder=3)
                for y, value in zip(ys, rows[column]):
                    ax.annotate(short_number(value), (value, y), xytext=(6, 0),
                                textcoords="offset points", va="center", color=INK, fontsize=8)
            axes[0].set_ylim(len(rows) - .5, -.5)
            fig.suptitle(f"{label} · {scope} training · seed 42")
            save(fig, out, f"cost_scope{number:02d}_{page:02d}")


if __name__ == "__main__":
    generate(Path.cwd())
