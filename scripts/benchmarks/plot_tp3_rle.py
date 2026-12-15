#!/usr/bin/env python3
"""Figures for the TP3 RLE campaign, from the summary.csv written by summarize_tp3_rle.py.

Usage: python3 scripts/benchmarks/plot_tp3_rle.py <summary.csv> [--out figures_tp3_rle] [--size 40]

Writes three PNG files:
  tp3_rle_volume_gain.png   volume written relative to raw float32 snapshots (one mesh size)
  tp3_rle_cost.png          compression cost as a percentage of the compute time (one mesh size)
  tp3_rle_volume_vs_size.png  data written (MB) versus mesh size
Requires matplotlib only.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
GRAY = "#b3b3b3"
# One colour per entity, kept identical from one figure to the next.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # adaptive / RLE everywhere / plain codes
VIOLET, YELLOW, GREEN = "#6a4ce2", "#f2a600", "#008a17"        # cost phases

LABELS = {
    "raw": "float32 brut",
    "raw_rle": "float32 + RLE",
    "q16": "16 bits",
    "q16_rle": "16 bits + RLE",
    "q16_adaptive": "16 bits + RLE adaptatif",
    "q8": "8 bits",
    "q8_rle": "8 bits + RLE",
    "q8_adaptive": "8 bits + RLE adaptatif",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
})


def fr(x, digits=1):
    """Number with a decimal comma."""
    return f"{x:.{digits}f}".replace(".", ",")


def load(path):
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[(int(row["size"]), row["setting"])] = {
                k: float(v) for k, v in row.items() if k not in ("size", "setting") and v != ""}
    return data


def style_axes(ax):
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(length=0)


def volume_gain(data, size, out):
    raw = data[(size, "raw")]["data_mb"]
    gains = {s: raw / data[(size, s)]["data_mb"] for s in LABELS if (size, s) in data}
    order = sorted(gains, key=gains.get)  # smallest first -> best at the top of a barh
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ys = range(len(order))
    colors = [BLUE if "adaptive" in s else GRAY for s in order]
    ax.barh(ys, [gains[s] for s in order], height=0.6, color=colors, edgecolor=SURFACE, linewidth=1.5)
    for y, s in zip(ys, order):
        # keep the label clear of the dashed reference line at 1
        x = max(gains[s], 1.0) + 0.08
        ax.text(x, y, f"{fr(gains[s])} ×", va="center", color=INK, fontsize=11)
    ax.axvline(1, color=INK2, linestyle=(0, (6, 4)), linewidth=1.5, zorder=3)
    ax.text(1.04, len(order) - 0.45, "1 × = snapshots bruts", color=INK2, fontsize=9.5, va="bottom")
    ax.set_yticks(list(ys), [LABELS[s] for s in order])
    ax.set_xlim(0, max(gains.values()) * 1.18)
    ax.set_xlabel("Volume écrit, par rapport aux snapshots float32 bruts (plus grand = mieux)")
    ax.set_title(f"Volume de données : gain de chaque réglage (maillage {size}³ éléments)",
                 loc="left", color=INK, fontsize=12.5, pad=14)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def cost(data, size, out):
    names = [s for s in LABELS if (size, s) in data]
    order = names[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    phases = [("quantize_s", "quantification", VIOLET), ("rle_s", "encodage RLE", YELLOW),
              ("write_s", "écriture", GREEN)]
    left = [0.0] * len(order)
    for key, label, color in phases:
        vals = [100 * data[(size, s)][key] / data[(size, s)]["compute_s"] for s in order]
        ax.barh(range(len(order)), vals, left=left, height=0.6, color=color, label=label,
                edgecolor=SURFACE, linewidth=1.5)
        left = [a + b for a, b in zip(left, vals)]
    for y, total in enumerate(left):
        ax.text(total + 0.04, y, f"{fr(total)} %", va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(order)), [LABELS[s] for s in order])
    ax.set_xlim(0, max(left) * 1.2)
    ax.set_xlabel("Temps de compression + écriture, en % du temps de calcul (plus petit = mieux)")
    ax.set_title(f"Coût de la compression (maillage {size}³ éléments)", loc="left",
                 color=INK, fontsize=12.5, pad=14)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def volume_vs_size(data, out):
    sizes = sorted({k[0] for k in data})
    series = [("raw", "float32 brut", INK2), ("q8_rle", "8 bits + RLE", ORANGE),
              ("q8", "8 bits", AQUA), ("q8_adaptive", "8 bits + RLE adaptatif", BLUE)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s, label, color in series:
        ys = [data[(n, s)]["data_mb"] for n in sizes]
        ax.plot(sizes, ys, color=color, linewidth=2, solid_capstyle="round", label=label)
        ax.plot(sizes[-1:], ys[-1:], "o", color=color, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2)
    ax.set_xticks(sizes)
    ax.set_xlabel("Éléments par côté du maillage")
    ax.set_ylabel("Données écrites (Mo)")
    ax.set_title("Données écrites selon la taille du maillage (8 bits)", loc="left",
                 color=INK, fontsize=12.5, pad=14)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summary", help="summary.csv from summarize_tp3_rle.py")
    parser.add_argument("--out", default="figures_tp3_rle", help="output folder")
    parser.add_argument("--size", type=int, default=None, help="mesh size for figures 1-2 (default: largest)")
    args = parser.parse_args()

    data = load(args.summary)
    size = args.size or max(k[0] for k in data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    volume_gain(data, size, out / "tp3_rle_volume_gain.png")
    cost(data, size, out / "tp3_rle_cost.png")
    volume_vs_size(data, out / "tp3_rle_volume_vs_size.png")
    print(f"3 figures -> {out}/")


if __name__ == "__main__":
    main()