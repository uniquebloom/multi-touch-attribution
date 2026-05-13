"""Plotting helpers for multi-touch attribution project."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from typing import List

PALETTE = sns.color_palette("Set2", 8)
MODEL_COLORS = dict(zip(
    ["last_touch", "first_touch", "linear", "time_decay", "markov_chain", "true_budget_share"],
    PALETTE
))
sns.set_theme(style="whitegrid")

CHANNELS_DISPLAY = {
    "paid_search": "Paid Search",
    "display": "Display",
    "email": "Email",
    "social": "Social",
    "organic": "Organic",
}


def plot_journey_sankey_proxy(df: pd.DataFrame) -> plt.Figure:
    """
    Heatmap of channel transition counts (proxy for a Sankey diagram).
    Rows = from-channel, columns = to-channel.
    """
    from collections import defaultdict
    counts = defaultdict(lambda: defaultdict(int))
    for cid, grp in df.groupby("customer_id"):
        seq = grp.sort_values("touch_order")["channel"].tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            counts[a][b] += 1

    channels = list(df["channel"].unique())
    mat = pd.DataFrame(0, index=channels, columns=channels)
    for a in counts:
        for b, v in counts[a].items():
            mat.loc[a, b] = v

    mat.index = [CHANNELS_DISPLAY.get(c, c) for c in mat.index]
    mat.columns = [CHANNELS_DISPLAY.get(c, c) for c in mat.columns]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", ax=ax, linewidths=0.5)
    ax.set_title("Channel transition counts (from → to)", fontsize=13, fontweight="bold")
    ax.set_xlabel("To channel")
    ax.set_ylabel("From channel")
    fig.tight_layout()
    return fig


def plot_attribution_comparison(comp_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart: budget share by channel for each model."""
    models = ["last_touch", "first_touch", "linear", "time_decay", "markov_chain", "true_budget_share"]
    labels = ["Last Touch", "First Touch", "Linear", "Time Decay", "Markov Chain", "True Share"]
    channels = comp_df["channel"].tolist()
    ch_labels = [CHANNELS_DISPLAY.get(c, c) for c in channels]

    x = np.arange(len(channels))
    width = 0.13
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (m, label) in enumerate(zip(models, labels)):
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, comp_df[m], width, label=label,
                      color=MODEL_COLORS[m],
                      edgecolor="white" if m != "true_budget_share" else "black",
                      linewidth=1.5 if m == "true_budget_share" else 0.5,
                      alpha=0.85 if m != "true_budget_share" else 1.0,
                      zorder=3 if m == "true_budget_share" else 2)

    ax.set_xticks(x)
    ax.set_xticklabels(ch_labels, fontsize=11)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_ylabel("Recommended budget share", fontsize=11)
    ax.set_title("Attribution model comparison — budget allocation by channel", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 0.55)
    fig.tight_layout()
    return fig


def plot_error_comparison(err_df: pd.DataFrame) -> plt.Figure:
    """Bar chart of MAE vs true budget share for each model."""
    labels = {
        "last_touch": "Last Touch", "first_touch": "First Touch",
        "linear": "Linear", "time_decay": "Time Decay", "markov_chain": "Markov Chain"
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [MODEL_COLORS[m] for m in err_df["model"]]
    bars = ax.bar([labels[m] for m in err_df["model"]], err_df["MAE"],
                  color=colors, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, err_df["MAE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("MAE vs true budget share (lower = better)", fontsize=11)
    ax.set_title("Attribution accuracy: mean absolute error per model", fontsize=13, fontweight="bold")
    ax.set_ylim(0, err_df["MAE"].max() * 1.3)
    fig.tight_layout()
    return fig


def plot_radarchart(comp_df: pd.DataFrame) -> plt.Figure:
    """Radar chart: each model's budget allocation vs truth across channels."""
    from matplotlib.patches import FancyArrowPatch
    models = ["last_touch", "first_touch", "linear", "time_decay", "markov_chain", "true_budget_share"]
    labels = ["Last Touch", "First Touch", "Linear", "Time Decay", "Markov Chain", "True Share"]
    channels = comp_df["channel"].tolist()
    ch_labels = [CHANNELS_DISPLAY.get(c, c) for c in channels]

    N = len(channels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for m, label in zip(models, labels):
        vals = comp_df[m].tolist() + [comp_df[m].iloc[0]]
        lw = 2.5 if m == "true_budget_share" else 1.3
        ls = "-" if m == "true_budget_share" else "--"
        ax.plot(angles, vals, lw=lw, ls=ls, label=label, color=MODEL_COLORS[m])
        if m == "true_budget_share":
            ax.fill(angles, vals, alpha=0.10, color=MODEL_COLORS[m])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ch_labels, fontsize=11)
    ax.set_title("Budget allocation radar: all models vs ground truth", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()
    return fig


def plot_journey_length_distribution(df: pd.DataFrame) -> plt.Figure:
    """Histogram of journey lengths, split by converted vs not."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for converted, label, color in [(True, "Converted", PALETTE[0]), (False, "Not converted", PALETTE[2])]:
        lens = df[df["journey_converted"] == converted].drop_duplicates("customer_id")["journey_len"]
        ax.hist(lens, bins=range(1, 9), alpha=0.65, label=label, color=color,
                density=True, edgecolor="white")
    ax.set_xlabel("Journey length (number of touches)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Journey length distribution by conversion outcome", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig
