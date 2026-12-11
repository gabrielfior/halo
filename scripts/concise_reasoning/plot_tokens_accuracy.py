"""Plots reasoning tokens against accuracy for the writeup, from competition/artifacts/eval/summary.json.

    uv run --no-project --python 3.12 --with matplotlib python scripts/concise_reasoning/plot_tokens_accuracy.py \
        competition/artifacts/eval/summary.json competition/writeup-assets/tokens-vs-accuracy.png
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker

matplotlib.use("Agg")

summary_path, out = sys.argv[1:3]
summary = json.loads(Path(summary_path).read_text())
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
models = [
    ("base", "Base", "#257de0", "o"),
    ("base+instruction", "Base told to think efficiently", "#f47230", "s"),
    ("trained", "Trained", "#00b894", "D"),
]
data = {
    f"{name} ({summary[f'base/{source}']['n']:,} problems)": [
        (summary[f"{key}/{source}"]["think_tokens_on_base_solved"], summary[f"{key}/{source}"]["accuracy_mean"])
        for key, *_ in models
    ]
    for source, name in (("math", "MATH"), ("gsm8k", "GSM8K"))
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, sharey=True)
for ax, (title, pts) in zip(axes, data.items(), strict=True):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    for (_, name, color, marker), (x, y) in zip(models, pts, strict=True):
        ax.scatter([x], [y], s=90, color=color, marker=marker, edgecolors="white", linewidths=2, zorder=3, label=name)
        ax.annotate(
            f"{x:,.0f} tokens\n{y:.3f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=TEXT,
        )
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold")
    ax.set_xlim(0, max(xs) * 1.18)
    ax.set_ylim(0.79, 0.93)
    ax.set_xlabel("Reasoning tokens per problem")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
axes[0].set_ylabel("Accuracy")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(
    0.01,
    0.005,
    "Reasoning tokens counted on the problems the base model solves at every seed. Up and left is better.\nMinistral 3 8B Reasoning, 3 seeds, temperature 0.7, 16,384-token context, vLLM 0.32.0, one H200.",
    fontsize=8.5,
    color=MUTED,
)
fig.tight_layout(rect=(0, 0.07, 1, 0.92))
fig.savefig(out, facecolor="white")
